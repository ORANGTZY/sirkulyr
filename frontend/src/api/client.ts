import type {
  AgentInvestigateRequest,
  AgentInvestigationReport,
  AlertEventResponse,
  CopilotDiagnoseRequest,
  CopilotDiagnoseResponse,
  DispatchedTicket,
  DriftCheckResponse,
  GatewayHealthResponse,
  GatewayStatsResponse,
  InferenceResponse,
  RackStatusSummary,
  TelemetryFrame,
  TicketDecisionRequest,
  TicketStatus,
} from "../types/api";

const API_KEY_STORAGE = "sirkulyr_gateway_api_key";

export function getStoredApiKey(): string {
  return sessionStorage.getItem(API_KEY_STORAGE) ?? "";
}

export function setStoredApiKey(key: string): void {
  const trimmed = key.trim();
  if (!trimmed) {
    sessionStorage.removeItem(API_KEY_STORAGE);
  } else {
    sessionStorage.setItem(API_KEY_STORAGE, trimmed);
  }
}

export class ApiClientError extends Error {
  status: number;
  requestId?: string;

  constructor(status: number, message: string, requestId?: string) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.requestId = requestId;
  }
}

async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  requiresAuth = true
): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (requiresAuth) {
    const apiKey = getStoredApiKey();
    if (!apiKey) {
      throw new ApiClientError(
        401,
        "Missing X-API-Key. Click 'API Key' in the top header and paste your GATEWAY_API_KEY."
      );
    }
    headers.set("X-API-Key", apiKey);
  }

  const resp = await fetch(path, { ...options, headers });
  const text = await resp.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = { detail: text };
    }
  }

  if (!resp.ok) {
    const errObj = (parsed ?? {}) as { detail?: string; request_id?: string };
    const detail = errObj.detail || `HTTP ${resp.status} ${resp.statusText}`;
    throw new ApiClientError(resp.status, detail, errObj.request_id);
  }
  return parsed as T;
}

export function fetchGatewayHealth(): Promise<GatewayHealthResponse> {
  return apiRequest<GatewayHealthResponse>("/api/v1/health", { method: "GET" }, false);
}

export function ingestTelemetry(frame: TelemetryFrame): Promise<InferenceResponse> {
  return apiRequest<InferenceResponse>("/api/v1/telemetry/ingest", {
    method: "POST",
    body: JSON.stringify(frame),
  });
}

export function diagnoseCopilot(req: CopilotDiagnoseRequest): Promise<CopilotDiagnoseResponse> {
  return apiRequest<CopilotDiagnoseResponse>("/api/v1/investigate", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

export function investigateAgent(req: AgentInvestigateRequest): Promise<AgentInvestigationReport> {
  return apiRequest<AgentInvestigationReport>("/api/v1/agent/investigate", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

export function fetchAgentTickets(
  statusFilter?: TicketStatus | "",
  limit = 15
): Promise<DispatchedTicket[]> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (statusFilter) {
    params.set("status", statusFilter);
  }
  return apiRequest<DispatchedTicket[]>(`/api/v1/agent/tickets?${params.toString()}`, {
    method: "GET",
  });
}

export function decideAgentTicket(
  ticketId: string,
  req: TicketDecisionRequest
): Promise<DispatchedTicket> {
  return apiRequest<DispatchedTicket>(
    `/api/v1/agent/tickets/${encodeURIComponent(ticketId)}/decision`,
    {
      method: "POST",
      body: JSON.stringify(req),
    }
  );
}

export function fetchGatewayStats(): Promise<GatewayStatsResponse> {
  return apiRequest<GatewayStatsResponse>("/api/v1/gateway/stats", { method: "GET" });
}

export function fetchAlerts(limit = 20): Promise<AlertEventResponse[]> {
  return apiRequest<AlertEventResponse[]>(`/api/v1/alerts?limit=${limit}`, { method: "GET" });
}

export function fetchRacks(): Promise<RackStatusSummary[]> {
  return apiRequest<RackStatusSummary[]>("/api/v1/racks", { method: "GET" });
}

export function checkDrift(
  rackId: string | null,
  recentMinutes: number,
  simulateDrift: boolean
): Promise<DriftCheckResponse> {
  return apiRequest<DriftCheckResponse>("/api/v1/guardrails/drift", {
    method: "POST",
    body: JSON.stringify({
      rack_id: rackId || null,
      recent_minutes: recentMinutes,
      simulate_drift: simulateDrift,
    }),
  });
}
