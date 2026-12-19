import type {
  CatalogResponse,
  RouteRequestPayload,
  RouteResponse,
  ServingCapacityPayload,
  ServingCapacityResponse,
  TrafficSimPayload,
  TrafficSimResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<{
  status: string;
  service: string;
  endpoints_configured: number;
  semantic_cache_entries: number;
  serving_models: number;
}> {
  return requestJson("/api/health");
}

export function fetchCatalog(): Promise<CatalogResponse> {
  return requestJson<CatalogResponse>("/api/catalog");
}

export function runRoutePrompt(payload: RouteRequestPayload): Promise<RouteResponse> {
  return requestJson<RouteResponse>("/api/route", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function resetSemanticCache(): Promise<{ status: string; semantic_cache_entries: number }> {
  return requestJson("/api/cache/reset", { method: "POST" });
}

export function computeServingCapacity(
  payload: ServingCapacityPayload
): Promise<ServingCapacityResponse> {
  return requestJson<ServingCapacityResponse>("/api/serving/capacity", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runTrafficSimulation(payload: TrafficSimPayload): Promise<TrafficSimResponse> {
  return requestJson<TrafficSimResponse>("/api/traffic/simulate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
