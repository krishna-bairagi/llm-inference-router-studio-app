import React, { useState } from "react";
import {
  AlertTriangle,
  Cpu,
  Gauge,
  HardDrive,
  Layers,
  Server,
  TrendingDown,
} from "lucide-react";
import type {
  GpuClusterSpec,
  KvDtype,
  ServingCapacityPayload,
  ServingCapacityResponse,
  ServingModelSpec,
  WeightDtype,
} from "../types";

interface ServingCapacityTabProps {
  models: ServingModelSpec[];
  gpuClusters: GpuClusterSpec[];
  params: ServingCapacityPayload;
  result: ServingCapacityResponse | null;
  loading: boolean;
  onChangeParams: (next: Partial<ServingCapacityPayload>) => void;
}

const WEIGHT_DTYPES: { id: WeightDtype; label: string; sub: string }[] = [
  { id: "FP16", label: "FP16 / BF16", sub: "2.0 B/param" },
  { id: "FP8", label: "FP8 (E4M3)", sub: "1.05 B/param" },
  { id: "INT4", label: "INT4 AWQ", sub: "0.56 B/param" },
];

const KV_DTYPES: { id: KvDtype; label: string; sub: string }[] = [
  { id: "FP16", label: "FP16 KV Cache", sub: "2 B/elem (Baseline)" },
  { id: "FP8", label: "FP8 KV Cache", sub: "1 B/elem (-50% VRAM)" },
];

const CONTEXT_PRESETS = [2048, 4096, 8192, 16384, 32768, 65536];

function formatMoneyCompact(val: number): string {
  if (val >= 1_000_000) return `$${(val / 1_000_000).toFixed(2)}M`;
  if (val >= 1_000) return `$${(val / 1_000).toFixed(1)}k`;
  return `$${val.toFixed(0)}`;
}

function formatBytesKb(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export const ServingCapacityTab: React.FC<ServingCapacityTabProps> = ({
  models,
  gpuClusters,
  params,
  result,
  loading,
  onChangeParams,
}) => {
  const [selectedVolumeIdx, setSelectedVolumeIdx] = useState<number>(6); // default 1M req/day

  const curve = result?.breakeven_curve ?? [];
  const activePoint = curve[Math.min(selectedVolumeIdx, Math.max(0, curve.length - 1))];

  // Build SVG log-scale Break-Even Chart coordinates
  const chartW = 640;
  const chartH = 264;
  const padL = 62;
  const padR = 20;
  const padT = 22;
  const padB = 40;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const allMonthlyVals = curve
    .flatMap((p) => [p.self_hosted_monthly_usd, p.frontier_api_monthly_usd, p.mid_tier_api_monthly_usd])
    .filter((v) => v > 0);
  const minLog = Math.log10(Math.max(100, Math.min(...(allMonthlyVals.length ? allMonthlyVals : [500])) * 0.7));
  const maxLog = Math.log10(Math.max(10000, Math.max(...(allMonthlyVals.length ? allMonthlyVals : [100000])) * 1.35));

  const xForIdx = (idx: number): number => {
    if (curve.length <= 1) return padL;
    return padL + (idx / (curve.length - 1)) * plotW;
  };

  const yForCost = (cost: number): number => {
    const safe = Math.max(100, cost);
    const norm = (Math.log10(safe) - minLog) / Math.max(0.1, maxLog - minLog);
    return padT + plotH - Math.max(0, Math.min(1, norm)) * plotH;
  };

  const makePath = (extractor: (p: typeof curve[number]) => number): string => {
    if (curve.length === 0) return "";
    return curve
      .map((p, idx) => `${idx === 0 ? "M" : "L"} ${xForIdx(idx).toFixed(1)} ${yForCost(extractor(p)).toFixed(1)}`)
      .join(" ");
  };

  const yTicks = [1_000, 10_000, 100_000, 1_000_000, 10_000_000].filter(
    (v) => Math.log10(v) >= minLog - 0.15 && Math.log10(v) <= maxLog + 0.15
  );

  return (
    <div className="tab-grid-two-col">
      {/* LEFT CONFIGURATION PANEL */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <Server size={17} className="text-sky" />
              vLLM PagedAttention &amp; Cluster Config
            </h2>
            <p className="panel-subtitle">
              Exact GQA KV-cache byte accounting, HBM memory-bandwidth roofline decode tok/s, and TCO break-even.
            </p>
          </div>
          {loading && <span className="badge badge-sky mono">Recalculating...</span>}
        </div>

        {/* Model Selector */}
        <div className="control-block">
          <span className="control-label">Open-Weight Serving Model</span>
          <div className="model-select-grid">
            {models.map((m) => (
              <button
                key={m.id}
                type="button"
                className={`select-card ${params.model_id === m.id ? "select-card-active" : ""}`}
                onClick={() => onChangeParams({ model_id: m.id })}
              >
                <div className="select-card-top">
                  <span className="select-card-name">{m.name}</span>
                  <span className="mono text-xs text-sky">{m.params_b}B</span>
                </div>
                <div className="select-card-sub mono">
                  {m.num_layers}L • {m.num_kv_heads} KVh • GQA {Math.round(m.num_q_heads / m.num_kv_heads)}:1
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* GPU Cluster Selector */}
        <div className="control-block">
          <span className="control-label">Target GPU Cluster</span>
          <div className="model-select-grid">
            {gpuClusters.map((g) => (
              <button
                key={g.id}
                type="button"
                className={`select-card ${params.gpu_cluster_id === g.id ? "select-card-active-violet" : ""}`}
                onClick={() => onChangeParams({ gpu_cluster_id: g.id })}
              >
                <div className="select-card-top">
                  <span className="select-card-name">{g.gpu_model}</span>
                  <span className="mono text-xs text-emerald">${g.hourly_cost_usd.toFixed(2)}/hr</span>
                </div>
                <div className="select-card-sub mono">
                  {g.total_vram_gb}GB VRAM • {(g.mem_bandwidth_gb_s / 1000).toFixed(2)} TB/s
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* Weight & KV Cache Precision */}
        <div className="control-block sliders-two-col">
          <div>
            <span className="control-label">Weight Quantization</span>
            <div className="pill-bar" style={{ marginTop: 6 }}>
              {WEIGHT_DTYPES.map((w) => (
                <button
                  key={w.id}
                  type="button"
                  className={`pill-btn ${params.weight_dtype === w.id ? "pill-btn-active" : ""}`}
                  onClick={() => onChangeParams({ weight_dtype: w.id })}
                >
                  {w.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="control-label">KV Cache Dtype</span>
            <div className="pill-bar" style={{ marginTop: 6 }}>
              {KV_DTYPES.map((kv) => (
                <button
                  key={kv.id}
                  type="button"
                  className={`pill-btn ${params.kv_dtype === kv.id ? "pill-btn-emerald" : ""}`}
                  onClick={() => onChangeParams({ kv_dtype: kv.id })}
                >
                  {kv.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Context Length & Concurrency */}
        <div className="control-block">
          <div className="control-label-row">
            <span className="control-label">Context Length (Tokens / Sequence)</span>
            <span className="mono text-sky font-semibold">{params.context_length.toLocaleString()} tok</span>
          </div>
          <div className="pill-bar" style={{ marginBottom: 8 }}>
            {CONTEXT_PRESETS.map((ctx) => (
              <button
                key={ctx}
                type="button"
                className={`pill-btn mono ${params.context_length === ctx ? "pill-btn-active" : ""}`}
                onClick={() => onChangeParams({ context_length: ctx })}
              >
                {ctx >= 1024 ? `${ctx / 1024}k` : ctx}
              </button>
            ))}
          </div>
        </div>

        <div className="control-block sliders-two-col">
          <div className="slider-box">
            <div className="control-label-row">
              <span className="control-label">Target Concurrency</span>
              <span className="mono text-violet font-semibold">{params.target_concurrency} reqs</span>
            </div>
            <input
              type="range"
              min={1}
              max={192}
              step={1}
              value={params.target_concurrency}
              onChange={(e) => onChangeParams({ target_concurrency: parseInt(e.target.value, 10) })}
              className="range-slider"
              aria-label="Target concurrent requests"
            />
            <div className="slider-meta-row">
              <span className="text-xs text-muted">Continuous batch size</span>
              <span className="mono text-xs text-muted">1 – 192</span>
            </div>
          </div>

          <div className="slider-box">
            <div className="control-label-row">
              <span className="control-label">vLLM VRAM Utilization</span>
              <span className="mono text-emerald font-semibold">
                {Math.round(params.gpu_memory_utilization * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={0.75}
              max={0.95}
              step={0.01}
              value={params.gpu_memory_utilization}
              onChange={(e) => onChangeParams({ gpu_memory_utilization: parseFloat(e.target.value) })}
              className="range-slider"
              aria-label="GPU memory utilization fraction"
            />
            <div className="slider-meta-row">
              <span className="text-xs text-muted">Default vLLM: 90%</span>
              <span className="mono text-xs text-muted">75% – 95%</span>
            </div>
          </div>
        </div>

        {/* Exact KV Formula Reference Card */}
        {result && (
          <div className="formula-card">
            <div className="formula-title">
              <Layers size={14} className="text-sky" /> Exact GQA KV-Cache Analytical Formula
            </div>
            <div className="formula-code mono">
              2 × {result.model.num_layers} layers × {result.model.num_kv_heads} kv_heads ×{" "}
              {result.model.head_dim} head_dim × {result.kv_dtype === "FP8" ? "1 B (FP8)" : "2 B (FP16)"} ={" "}
              <span className="text-emerald">{result.kv_bytes_per_token.toLocaleString()} B/tok</span> (
              {formatBytesKb(result.kv_bytes_per_token)})
            </div>
            <div className="formula-sub">
              PagedAttention 16-token block = <span className="mono">{result.paged_block_kb.toFixed(1)} KB</span> •{" "}
              {result.context_length.toLocaleString()}-tok session ={" "}
              <span className="mono">{result.kv_per_request_mb.toFixed(1)} MB/req</span> (incl. 4% block frag)
            </div>
          </div>
        )}
      </section>

      {/* RIGHT CAPACITY & BREAK-EVEN ANALYTICS PANEL */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <HardDrive size={17} className="text-emerald" />
              GPU VRAM Allocation &amp; FinOps Break-Even
            </h2>
            <p className="panel-subtitle">
              Real-time vLLM capacity headroom and monthly self-hosted vs managed API break-even trajectory.
            </p>
          </div>
          {result && (
            <span className={`badge mono ${result.fits_in_vram ? "badge-emerald" : "badge-rose"}`}>
              {result.fits_in_vram ? "FITS IN VRAM" : "OOM — EXCEEDS VRAM"}
            </span>
          )}
        </div>

        {!result ? (
          <div className="empty-state">Calculating vLLM serving envelope...</div>
        ) : (
          <div className="result-stack">
            {/* OOM Alert if doesn't fit */}
            {!result.fits_in_vram && (
              <div className="alert-banner alert-rose">
                <AlertTriangle size={16} />
                <span>
                  Weights ({result.memory.weights_gb} GB) + CUDA runtime ({result.memory.cuda_graphs_overhead_gb} GB)
                  exceed usable VRAM ({result.memory.usable_vram_gb} GB) on {result.gpu_cluster.name}. Quantize to
                  FP8/INT4 or scale tensor parallelism (2x/4x H100).
                </span>
              </div>
            )}

            {/* 4 Key Serving KPIs */}
            <div className="kpi-grid-4">
              <div className="kpi-card">
                <span className="kpi-label">KV Cache / Token</span>
                <span className="kpi-value mono text-sky">
                  {formatBytesKb(result.kv_bytes_per_token)}
                </span>
                <span className="kpi-sub">
                  {result.kv_memory_savings_pct > 0
                    ? `-${result.kv_memory_savings_pct}% vs FP16`
                    : `GQA ${result.gqa_ratio}:1 baseline`}
                </span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">Max Concurrency</span>
                <span
                  className={`kpi-value mono ${
                    result.concurrency_within_budget ? "text-emerald" : "text-amber"
                  }`}
                >
                  {result.max_concurrent_requests}
                </span>
                <span className="kpi-sub">
                  Active batch: {result.effective_batch_size} / {result.target_concurrency}
                </span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">System Throughput</span>
                <span className="kpi-value mono text-violet">
                  {result.system_throughput_tps.toLocaleString()} tok/s
                </span>
                <span className="kpi-sub">
                  {result.per_user_decode_tps} tok/s/user • {result.requests_per_sec} req/s
                </span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">Est. Prefill TTFT</span>
                <span className="kpi-value mono text-sky">
                  {result.fits_in_vram ? `${result.estimated_ttft_ms} ms` : "OOM"}
                </span>
                <span className="kpi-sub">
                  ${result.monthly_single_replica_usd.toLocaleString()}/mo replica
                </span>
              </div>
            </div>

            {/* Stacked GPU VRAM Bar */}
            <div className="subpanel">
              <div className="subpanel-header">
                <h3>
                  <Cpu size={14} className="text-sky" /> GPU VRAM Allocation ({result.memory.total_vram_gb} GB Total)
                </h3>
                <span className="mono text-xs text-muted">
                  Usable: {result.memory.usable_vram_gb} GB ({Math.round(params.gpu_memory_utilization * 100)}%)
                </span>
              </div>
              <div className="vram-bar-track" role="img" aria-label="Stacked GPU VRAM allocation bar">
                <div
                  className="vram-seg vram-weights"
                  style={{ width: `${Math.min(100, result.memory.weights_pct)}%` }}
                  title={`Model Weights: ${result.memory.weights_gb} GB`}
                />
                {result.fits_in_vram && (
                  <>
                    <div
                      className="vram-seg vram-kv"
                      style={{ width: `${result.memory.active_kv_pct}%` }}
                      title={`Active KV Cache: ${result.memory.active_kv_cache_gb} GB`}
                    />
                    <div
                      className="vram-seg vram-overhead"
                      style={{ width: `${result.memory.overhead_pct}%` }}
                      title={`CUDA Graphs & Activations: ${result.memory.cuda_graphs_overhead_gb} GB`}
                    />
                    <div
                      className="vram-seg vram-headroom"
                      style={{ width: `${result.memory.headroom_pct}%` }}
                      title={`Free KV Headroom: ${result.memory.free_headroom_gb} GB`}
                    />
                    <div
                      className="vram-seg vram-reserve"
                      style={{ width: `${result.memory.reserve_pct}%` }}
                      title={`Unallocated Reserve: ${result.memory.unallocated_reserve_gb} GB`}
                    />
                  </>
                )}
              </div>
              <div className="vram-legend">
                <div className="legend-item">
                  <span className="legend-dot vram-weights" />
                  <span>Weights</span>
                  <strong className="mono">{result.memory.weights_gb} GB</strong>
                </div>
                <div className="legend-item">
                  <span className="legend-dot vram-kv" />
                  <span>Active KV</span>
                  <strong className="mono">{result.memory.active_kv_cache_gb} GB</strong>
                </div>
                <div className="legend-item">
                  <span className="legend-dot vram-overhead" />
                  <span>CUDA Graphs</span>
                  <strong className="mono">{result.memory.cuda_graphs_overhead_gb} GB</strong>
                </div>
                <div className="legend-item">
                  <span className="legend-dot vram-headroom" />
                  <span>KV Headroom</span>
                  <strong className="mono">{result.memory.free_headroom_gb} GB</strong>
                </div>
                <div className="legend-item">
                  <span className="legend-dot vram-reserve" />
                  <span>Reserve</span>
                  <strong className="mono">{result.memory.unallocated_reserve_gb} GB</strong>
                </div>
              </div>
            </div>

            {/* Interactive SVG Break-Even Chart */}
            <div className="subpanel">
              <div className="subpanel-header">
                <h3>
                  <TrendingDown size={15} className="text-emerald" /> Self-Hosted vLLM vs Managed API Monthly Cost
                </h3>
                {result.breakeven_daily_req_vs_frontier ? (
                  <span className="badge badge-emerald mono">
                    Break-Even vs Frontier: ~{result.breakeven_daily_req_vs_frontier.toLocaleString()} req/day
                  </span>
                ) : (
                  <span className="badge badge-rose mono">Requires Valid VRAM Fit</span>
                )}
              </div>

              <div className="chart-legend-bar">
                <span className="chart-legend-chip">
                  <span className="swatch swatch-violet" /> Frontier API (Claude/GPT-4o)
                </span>
                <span className="chart-legend-chip">
                  <span className="swatch swatch-sky" /> Mid-Tier API (Flash/Mini)
                </span>
                <span className="chart-legend-chip">
                  <span className="swatch swatch-emerald" /> Self-Hosted vLLM ({result.gpu_cluster.gpu_model})
                </span>
              </div>

              <div className="svg-chart-wrap">
                <svg
                  viewBox={`0 0 ${chartW} ${chartH}`}
                  className="breakeven-svg"
                  role="img"
                  aria-label="Self-hosted vLLM vs managed API monthly cost break-even chart"
                >
                  {/* Horizontal Grid & Y Labels */}
                  {yTicks.map((tick) => {
                    const y = yForCost(tick);
                    return (
                      <g key={tick}>
                        <line
                          x1={padL}
                          y1={y}
                          x2={chartW - padR}
                          y2={y}
                          stroke="rgba(148,163,184,0.14)"
                          strokeDasharray="3 4"
                        />
                        <text
                          x={padL - 8}
                          y={y + 4}
                          textAnchor="end"
                          fill="#94a3b8"
                          fontSize="10.5"
                          className="mono"
                        >
                          {formatMoneyCompact(tick)}
                        </text>
                      </g>
                    );
                  })}

                  {/* Vertical Active Selection Guide */}
                  {activePoint && (
                    <line
                      x1={xForIdx(selectedVolumeIdx)}
                      y1={padT}
                      x2={xForIdx(selectedVolumeIdx)}
                      y2={chartH - padB}
                      stroke="rgba(56,189,248,0.45)"
                      strokeWidth="1.5"
                      strokeDasharray="4 3"
                    />
                  )}

                  {/* Curves */}
                  <path
                    d={makePath((p) => p.frontier_api_monthly_usd)}
                    fill="none"
                    stroke="#a78bfa"
                    strokeWidth="2.5"
                    strokeLinecap="round"
                  />
                  <path
                    d={makePath((p) => p.mid_tier_api_monthly_usd)}
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="2.2"
                    strokeDasharray="6 4"
                    strokeLinecap="round"
                  />
                  {result.fits_in_vram && (
                    <path
                      d={makePath((p) => p.self_hosted_monthly_usd)}
                      fill="none"
                      stroke="#34d399"
                      strokeWidth="2.8"
                      strokeLinecap="round"
                    />
                  )}

                  {/* Interactive Points & X Axis Labels */}
                  {curve.map((pt, idx) => {
                    const x = xForIdx(idx);
                    const isSelected = idx === selectedVolumeIdx;
                    return (
                      <g
                        key={pt.daily_requests}
                        onClick={() => setSelectedVolumeIdx(idx)}
                        style={{ cursor: "pointer" }}
                      >
                        <circle
                          cx={x}
                          cy={yForCost(pt.frontier_api_monthly_usd)}
                          r={isSelected ? 5 : 3.2}
                          fill="#a78bfa"
                          stroke="#050810"
                          strokeWidth="1.5"
                        />
                        <circle
                          cx={x}
                          cy={yForCost(pt.mid_tier_api_monthly_usd)}
                          r={isSelected ? 4.5 : 2.8}
                          fill="#38bdf8"
                          stroke="#050810"
                          strokeWidth="1.5"
                        />
                        {result.fits_in_vram && (
                          <circle
                            cx={x}
                            cy={yForCost(pt.self_hosted_monthly_usd)}
                            r={isSelected ? 5.5 : 3.5}
                            fill="#34d399"
                            stroke="#050810"
                            strokeWidth="1.5"
                          />
                        )}
                        <text
                          x={x}
                          y={chartH - 14}
                          textAnchor="middle"
                          fill={isSelected ? "#f1f5f9" : "#94a3b8"}
                          fontWeight={isSelected ? "700" : "400"}
                          fontSize="10.5"
                          className="mono"
                        >
                          {pt.volume_label}
                        </text>
                      </g>
                    );
                  })}
                  <text
                    x={padL + plotW / 2}
                    y={chartH - 1}
                    textAnchor="middle"
                    fill="#64748b"
                    fontSize="10"
                  >
                    Daily Request Volume (Click any point to inspect monthly economics)
                  </text>
                </svg>
              </div>

              {/* Selected Volume Point Inspection Strip */}
              {activePoint && (
                <div className="point-inspector">
                  <div className="point-cell">
                    <span className="point-lbl">Volume</span>
                    <strong className="mono text-sky">{activePoint.volume_label} req/day</strong>
                  </div>
                  <div className="point-cell">
                    <span className="point-lbl">vLLM Replicas</span>
                    <strong className="mono text-emerald">
                      {result.fits_in_vram ? `${activePoint.replicas_needed}x cluster` : "OOM"}
                    </strong>
                  </div>
                  <div className="point-cell">
                    <span className="point-lbl">Self-Hosted / Mo</span>
                    <strong className="mono text-emerald">
                      {result.fits_in_vram ? formatMoneyCompact(activePoint.self_hosted_monthly_usd) : "N/A"}
                    </strong>
                  </div>
                  <div className="point-cell">
                    <span className="point-lbl">Frontier API / Mo</span>
                    <strong className="mono text-violet">
                      {formatMoneyCompact(activePoint.frontier_api_monthly_usd)}
                    </strong>
                  </div>
                  <div className="point-cell">
                    <span className="point-lbl">Effective $/1M Tok</span>
                    <strong className="mono text-sky">
                      {result.fits_in_vram ? `$${activePoint.self_hosted_cost_per_1m_tokens.toFixed(2)}` : "N/A"}
                    </strong>
                  </div>
                </div>
              )}
            </div>

            {/* Engineering Advisories */}
            <div className="subpanel">
              <div className="subpanel-header">
                <h3>
                  <Gauge size={14} className="text-violet" /> Capacity &amp; Serving Recommendations
                </h3>
              </div>
              <ul className="advisory-list">
                {result.advisory_notes.map((note, idx) => (
                  <li key={idx}>{note}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
