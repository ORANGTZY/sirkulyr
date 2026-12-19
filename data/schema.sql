-- Sirkulyr Phase 1-3 schema. Idempotent: safe to re-run.
-- NOTE: no credentials live here. The read-only role is created WITHOUT a password;
-- generate_dummy_data.py sets it from $SIRKULYR_RO_PASSWORD at load time.

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------- tables
CREATE TABLE IF NOT EXISTS gpu_racks (
    rack_id          TEXT PRIMARY KEY,
    site             TEXT             NOT NULL,
    row_label        TEXT             NOT NULL,
    gpu_model        TEXT             NOT NULL,
    gpu_count        SMALLINT         NOT NULL CHECK (gpu_count > 0),
    rated_power_kw   DOUBLE PRECISION NOT NULL CHECK (rated_power_kw > 0),
    cdu_model        TEXT             NOT NULL,
    commissioned_at  DATE             NOT NULL
);

CREATE TABLE IF NOT EXISTS cdu_telemetry (
    id                   BIGSERIAL PRIMARY KEY,
    rack_id              TEXT             NOT NULL REFERENCES gpu_racks (rack_id),
    ts                   TIMESTAMPTZ      NOT NULL,
    supply_temp_c        DOUBLE PRECISION,           -- coolant to rack
    return_temp_c        DOUBLE PRECISION,           -- coolant from rack
    flow_lpm             DOUBLE PRECISION,
    pump_rpm             DOUBLE PRECISION,
    pump_power_w         DOUBLE PRECISION,
    pump_vibration_mm_s  DOUBLE PRECISION,
    inlet_pressure_kpa   DOUBLE PRECISION,
    outlet_pressure_kpa  DOUBLE PRECISION,
    gpu_temp_max_c       DOUBLE PRECISION,
    gpu_power_kw         DOUBLE PRECISION,
    ambient_temp_c       DOUBLE PRECISION,
    leak_sensor          BOOLEAN          NOT NULL DEFAULT FALSE,
    throttle_event       BOOLEAN          NOT NULL DEFAULT FALSE,
    anomaly_label        TEXT             NOT NULL DEFAULT 'normal'
        CHECK (anomaly_label IN ('normal', 'pump_degradation', 'leak', 'fouling')),
    UNIQUE (rack_id, ts)
);
CREATE INDEX IF NOT EXISTS idx_cdu_telemetry_ts ON cdu_telemetry (ts);

-- Populated by feature_engineering.sql
CREATE TABLE IF NOT EXISTS ml_features_cdu (
    rack_id                 TEXT             NOT NULL REFERENCES gpu_racks (rack_id),
    ts                      TIMESTAMPTZ      NOT NULL,
    hour_of_day             SMALLINT,
    day_of_week             SMALLINT,
    gpu_temp_max_c          DOUBLE PRECISION,
    gpu_power_kw            DOUBLE PRECISION,
    supply_temp_c           DOUBLE PRECISION,
    delta_t_c               DOUBLE PRECISION,
    heat_load_kw            DOUBLE PRECISION,
    pressure_drop_kpa       DOUBLE PRECISION,
    thermal_resistance      DOUBLE PRECISION,
    flow_per_kw             DOUBLE PRECISION,
    gpu_temp_mean_15m       DOUBLE PRECISION,
    gpu_temp_std_15m        DOUBLE PRECISION,
    gpu_temp_max_15m        DOUBLE PRECISION,
    gpu_temp_slope_5m       DOUBLE PRECISION,
    gpu_power_mean_15m      DOUBLE PRECISION,
    flow_mean_15m           DOUBLE PRECISION,
    flow_std_15m            DOUBLE PRECISION,
    flow_drop_pct_60m       DOUBLE PRECISION,
    inlet_pressure_mean_15m DOUBLE PRECISION,
    inlet_pressure_slope_5m DOUBLE PRECISION,
    pump_rpm_mean_15m       DOUBLE PRECISION,
    pump_power_per_rpm      DOUBLE PRECISION,
    vibration_mean_15m      DOUBLE PRECISION,
    leak_sensor_any_15m     BOOLEAN,
    is_throttling_now       BOOLEAN,
    label_throttle_15m      BOOLEAN          NOT NULL,   -- throttle in (ts, ts+15m]
    label_anomaly_60m       BOOLEAN          NOT NULL,   -- any anomaly in (ts, ts+60m]
    PRIMARY KEY (rack_id, ts)
);

-- Populated by rag/ingest_sops.py (384-d embeddings from all-MiniLM-L6-v2)
CREATE TABLE IF NOT EXISTS sop_document_chunks (
    chunk_id      TEXT PRIMARY KEY,
    sop_id        TEXT        NOT NULL,
    doc_filename  TEXT        NOT NULL,
    title         TEXT        NOT NULL,
    section       TEXT        NOT NULL,
    page_number   INTEGER     NOT NULL CHECK (page_number > 0),
    chunk_index   INTEGER     NOT NULL CHECK (chunk_index >= 0),
    content       TEXT        NOT NULL,
    metadata      JSONB       NOT NULL DEFAULT '{}'::jsonb,
    embedding     vector(384) NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sop_document_chunks_sop_id ON sop_document_chunks (sop_id);
CREATE INDEX IF NOT EXISTS idx_sop_document_chunks_embedding_hnsw
    ON sop_document_chunks USING hnsw (embedding vector_cosine_ops);

-- Populated asynchronously by Go Gateway -> FastAPI `/internal/alerts` (Phase 4)
CREATE TABLE IF NOT EXISTS alert_events (
    alert_id        BIGSERIAL PRIMARY KEY,
    incident_id     TEXT        NOT NULL,
    rack_id         TEXT        NOT NULL,
    severity        TEXT        NOT NULL
        CHECK (severity IN ('ADVISORY', 'WARNING', 'CRITICAL', 'EMERGENCY')),
    alert_type      TEXT        NOT NULL,
    summary         TEXT        NOT NULL,
    payload         JSONB       NOT NULL DEFAULT '{}'::jsonb,
    dispatched_via  TEXT        NOT NULL DEFAULT 'structured_log+db',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_alert_events_created_at ON alert_events (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alert_events_rack_id ON alert_events (rack_id);

-- Populated by Phase 5.5 LangGraph SirkulyrAgent via least-privilege `sirkulyr_agent_writer`
CREATE TABLE IF NOT EXISTS agent_action_logs (
    ticket_id               VARCHAR(36) PRIMARY KEY,
    rack_id                 VARCHAR(24) NOT NULL REFERENCES gpu_racks (rack_id),
    recommended_action      VARCHAR(64) NOT NULL,
    severity                VARCHAR(16) NOT NULL
        CHECK (severity IN ('OK', 'WARNING', 'CRITICAL')),
    status                  VARCHAR(32) NOT NULL
        CHECK (status IN ('EXECUTED', 'PENDING_APPROVAL', 'APPROVED', 'REJECTED')),
    requires_human_approval BOOLEAN     NOT NULL DEFAULT FALSE,
    rationale               TEXT        NOT NULL,
    citations_json          JSONB       NOT NULL DEFAULT '[]'::jsonb,
    tool_trace_json         JSONB       NOT NULL DEFAULT '[]'::jsonb,
    approved_by             VARCHAR(64),
    decision_note           TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_agent_action_logs_created_at ON agent_action_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_action_logs_status ON agent_action_logs (status);

-- Least-privilege roles:
-- 1. `sirkulyr_readonly`: SELECT-only across telemetry, features, SOP chunks, alerts, and action logs.
-- 2. `sirkulyr_agent_writer`: SELECT on `gpu_racks` + SELECT/INSERT/UPDATE on `agent_action_logs` only.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sirkulyr_readonly') THEN
        CREATE ROLE sirkulyr_readonly LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sirkulyr_agent_writer') THEN
        CREATE ROLE sirkulyr_agent_writer LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
    END IF;
END
$$;

REVOKE ALL ON ALL TABLES IN SCHEMA public FROM sirkulyr_readonly;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM sirkulyr_agent_writer;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

GRANT USAGE ON SCHEMA public TO sirkulyr_readonly;
GRANT SELECT ON gpu_racks, cdu_telemetry, ml_features_cdu, sop_document_chunks, alert_events, agent_action_logs
    TO sirkulyr_readonly;

GRANT USAGE ON SCHEMA public TO sirkulyr_agent_writer;
GRANT SELECT ON gpu_racks TO sirkulyr_agent_writer;
GRANT SELECT, INSERT, UPDATE ON agent_action_logs TO sirkulyr_agent_writer;

DO $$
BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO sirkulyr_readonly', current_database());
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO sirkulyr_agent_writer', current_database());
END
$$;
