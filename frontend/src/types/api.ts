export type AlertSeverity = "NORMAL" | "ADVISORY" | "WARNING" | "CRITICAL" | "EMERGENCY";

export type DiagnosisCategory =
  | "THERMAL_THROTTLING_RISK"
  | "COOLANT_LEAK"
  | "PUMP_DEGRADATION"
  | "COLD_PLATE_FOULING"
  | "FACILITY_CHW_EXCURSION"
  | "SENSOR_FAULT_OR_FALSE_ALARM";

export interface TelemetryFrame {
  incident_id?: string;
  rack_id: string;
  gpu_model: string;
  rated_power_kw: number;
  supply_temp_c: number;
  return_temp_c: number;
  flow_lpm: number | null;
  pump_rpm: number;
  pump_power_w: number;
  pump_vibration_mm_s: number | null;
  inlet_pressure_kpa: number | null;
  outlet_pressure_kpa: number | null;
  gpu_temp_max_c: number;
  gpu_power_kw: number;
  ambient_temp_c: number | null;
  leak_sensor: boolean;
  gpu_temp_slope_5m?: number;
  inlet_pressure_slope_5m?: number;
  flow_drop_pct_60m?: number;
  flow_std_15m?: number;
}

export interface ShapDriver {
  feature: string;
  shap_value: number;
  feature_value: number | null;
}

export interface InferenceResponse {
  incident_id: string;
  rack_id: string;
  timestamp_utc: string;
  cpp_heat_load_kw: number | null;
  cpp_thermal_resistance: number | null;
  cpp_hard_rule_mask: number;
  cpp_hard_rule_flags: string[];
  xgb_throttle_prob_15m: number;
  xgb_threshold: number;
  throttle_alert: boolean;
  top_shap_drivers: ShapDriver[];
  lstm_recon_error: number;
  lstm_threshold: number;
  anomaly_alert: boolean;
  cusum_alert: string | null;
  severity: AlertSeverity;
  requires_alert_dispatch: boolean;
  alert_summary: string | null;
  latency_ms: number;
}

export interface SopCitation {
  chunk_id: string;
  sop_id: string;
  section: string;
  page_number: number;
  quote_or_rule: string;
}

export interface MitigationAction {
  step_order: number;
  target_subsystem:
    | "GPU_CLUSTER"
    | "CDU_HYDRAULIC"
    | "FACILITY_CHW"
    | "ELECTRICAL_EPO"
    | "INSTRUMENTATION";
  action: string;
  safety_check: string;
  citation_id: string;
}

export interface MitigationReport {
  incident_id: string;
  severity: Exclude<AlertSeverity, "NORMAL">;
  primary_diagnosis: DiagnosisCategory;
  reasoning_summary: string;
  immediate_actions: MitigationAction[];
  prohibited_actions: string[];
  escalation_target: string;
  citations: SopCitation[];
  confidence: number;
  grounding_verified: boolean;
  security_flags: string[];
  recommended_action: string;
}

export interface RetrievedChunk {
  chunk_id: string;
  sop_id: string;
  title: string;
  section: string;
  page_number: number;
  similarity: number;
  content: string;
}

export interface CopilotDiagnoseRequest {
  operator_query: string;
  telemetry: TelemetryFrame;
  prompt_version?: "v1" | "v2";
  offline?: boolean;
}

export interface CopilotDiagnoseResponse {
  incident_id: string;
  prompt_version: string;
  offline_mode: boolean;
  inference: InferenceResponse;
  report: MitigationReport;
  retrieved_chunks: RetrievedChunk[];
  citation_precision: number;
  trace_id: string | null;
  latency_ms: number;
}

export interface GatewayHealthResponse {
  gateway: string;
  backend_reachable: boolean;
  status: "healthy" | "degraded";
  workers: number;
}

export interface GatewayStatsResponse {
  worker_pool: {
    in_flight: number;
    processed: number;
    upstream_errors: number;
    queue_rejected: number;
  };
  rate_limiter: {
    rps: number;
    burst: number;
    allowed: number;
    rejected: number;
  };
  alert_dispatcher: {
    enqueued: number;
    dispatched: number;
    dropped: number;
  };
}

export interface AlertEventResponse {
  alert_id: number;
  incident_id: string;
  rack_id: string;
  severity: string;
  alert_type: string;
  summary: string;
  dispatched_via: string;
  created_at: string;
}

export interface RackStatusSummary {
  rack_id: string;
  site: string;
  row_label: string;
  gpu_model: string;
  gpu_count: number;
  rated_power_kw: number;
  latest_ts: string | null;
  gpu_temp_max_c: number | null;
  supply_temp_c: number | null;
  flow_lpm: number | null;
  inlet_pressure_kpa: number | null;
  leak_sensor: boolean | null;
  throttle_event: boolean | null;
}

export interface DriftFeatureMetric {
  feature: string;
  ks_stat: number;
  p_value: number;
  ks_drift: boolean;
  psi: number;
  psi_status: "stable" | "moderate" | "significant";
}

export interface CusumPoint {
  step: number;
  s_pos: number;
  s_neg: number;
  threshold: number;
}

export interface DriftCheckResponse {
  rack_id: string | null;
  simulated_drift: boolean;
  reference_rows: number;
  current_rows: number;
  ks_flagged_count: number;
  psi_significant_count: number;
  cusum_pump_alarm: boolean;
  cusum_leak_alarm: boolean;
  cusum_fouling_alarm: boolean;
  cusum_series: CusumPoint[];
  top_features: DriftFeatureMetric[];
}

export type AgentActionType =
  | "INCREASE_PUMP_RPM"
  | "MIGRATE_GPU_WORKLOAD"
  | "FAILOVER_REDUNDANT_PUMP"
  | "ISOLATE_MANIFOLD"
  | "SCHEDULE_HX_FLUSH"
  | "ESCALATE_MANUAL_INSPECTION"
  | "MONITOR_ONLY";

export type TicketSeverity = "OK" | "WARNING" | "CRITICAL";
export type TicketStatus = "EXECUTED" | "PENDING_APPROVAL" | "APPROVED" | "REJECTED";

export interface AgentStepTrace {
  step_number: number;
  tool_name: string;
  tool_args: Record<string, unknown>;
  observation_summary: string;
  duration_ms: number;
}

export interface DispatchedTicket {
  ticket_id: string;
  rack_id: string;
  recommended_action: AgentActionType;
  severity: TicketSeverity;
  status: TicketStatus;
  requires_human_approval: boolean;
  rationale: string;
  citations_json: Record<string, unknown>[];
  tool_trace_json: Record<string, unknown>[];
  approved_by: string | null;
  decision_note: string | null;
  webhook_triggered: boolean;
  created_at: string;
  updated_at: string;
}

export interface AgentInvestigateRequest {
  operator_query: string;
  telemetry: TelemetryFrame;
  offline?: boolean;
}

export interface AgentInvestigationReport {
  incident_id: string;
  prompt_version: string;
  offline_mode: boolean;
  mitigation_report: MitigationReport;
  agent_trace: AgentStepTrace[];
  dispatched_ticket: DispatchedTicket | null;
  retrieved_chunks: RetrievedChunk[];
  citation_precision: number;
  total_tool_calls: number;
  total_latency_ms: number;
  trace_id: string | null;
}

export interface TicketDecisionRequest {
  decision: "APPROVED" | "REJECTED";
  approved_by: string;
  decision_note?: string;
}
