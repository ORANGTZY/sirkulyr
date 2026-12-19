-- Builds ml_features_cdu from cdu_telemetry (run as the owner role, not the read-only one).
-- Assumes a regular 1-minute cadence per rack (row-based windows: 15 rows = 15 min).
-- All features use only the current and PAST rows; labels use strictly FUTURE rows
-- (no leakage). Rows without a full 60 min history / 60 min horizon are dropped.

BEGIN;

TRUNCATE ml_features_cdu;

INSERT INTO ml_features_cdu
WITH base AS (
    SELECT
        t.*,
        ROW_NUMBER() OVER w_all                                        AS rn,
        COUNT(*)     OVER w_fut15                                      AS n_fut15,
        COUNT(*)     OVER w_fut60                                      AS n_fut60,
        BOOL_OR(t.throttle_event)              OVER w_fut15            AS thr_fut15,
        BOOL_OR(t.anomaly_label <> 'normal')   OVER w_fut60            AS anom_fut60,
        AVG(t.gpu_temp_max_c)       OVER w_15                          AS gpu_temp_mean_15m,
        STDDEV_SAMP(t.gpu_temp_max_c) OVER w_15                        AS gpu_temp_std_15m,
        MAX(t.gpu_temp_max_c)       OVER w_15                          AS gpu_temp_max_15m,
        LAG(t.gpu_temp_max_c, 5)    OVER w_all                         AS gpu_temp_lag5,
        AVG(t.gpu_power_kw)         OVER w_15                          AS gpu_power_mean_15m,
        AVG(t.flow_lpm)             OVER w_15                          AS flow_mean_15m,
        STDDEV_SAMP(t.flow_lpm)     OVER w_15                          AS flow_std_15m,
        AVG(t.flow_lpm)             OVER w_60                          AS flow_mean_60m,
        AVG(t.inlet_pressure_kpa)   OVER w_15                          AS inlet_pressure_mean_15m,
        LAG(t.inlet_pressure_kpa, 5) OVER w_all                        AS inlet_pressure_lag5,
        AVG(t.pump_rpm)             OVER w_15                          AS pump_rpm_mean_15m,
        AVG(t.pump_vibration_mm_s)  OVER w_15                          AS vibration_mean_15m,
        BOOL_OR(t.leak_sensor)      OVER w_15                          AS leak_sensor_any_15m
    FROM cdu_telemetry t
    WINDOW
        w_all   AS (PARTITION BY t.rack_id ORDER BY t.ts),
        w_15    AS (PARTITION BY t.rack_id ORDER BY t.ts ROWS BETWEEN 14 PRECEDING AND CURRENT ROW),
        w_60    AS (PARTITION BY t.rack_id ORDER BY t.ts ROWS BETWEEN 59 PRECEDING AND CURRENT ROW),
        w_fut15 AS (PARTITION BY t.rack_id ORDER BY t.ts ROWS BETWEEN 1 FOLLOWING AND 15 FOLLOWING),
        w_fut60 AS (PARTITION BY t.rack_id ORDER BY t.ts ROWS BETWEEN 1 FOLLOWING AND 60 FOLLOWING)
)
SELECT
    b.rack_id,
    b.ts,
    EXTRACT(HOUR FROM b.ts AT TIME ZONE 'UTC')::SMALLINT,
    EXTRACT(DOW  FROM b.ts AT TIME ZONE 'UTC')::SMALLINT,
    b.gpu_temp_max_c,
    b.gpu_power_kw,
    b.supply_temp_c,
    b.return_temp_c - b.supply_temp_c                                           AS delta_t_c,
    -- Q [kW] = flow[L/min] * 0.98 kg/L / 60 * cp(3.9 kJ/kg.K, PG25) * dT
    b.flow_lpm * 0.98 / 60.0 * 3.9 * (b.return_temp_c - b.supply_temp_c)        AS heat_load_kw,
    b.inlet_pressure_kpa - b.outlet_pressure_kpa                                AS pressure_drop_kpa,
    (b.gpu_temp_max_c - b.supply_temp_c) / NULLIF(b.gpu_power_kw, 0)            AS thermal_resistance,
    b.flow_lpm / NULLIF(b.gpu_power_kw, 0)                                      AS flow_per_kw,
    b.gpu_temp_mean_15m,
    b.gpu_temp_std_15m,
    b.gpu_temp_max_15m,
    (b.gpu_temp_max_c - b.gpu_temp_lag5) / 5.0                                  AS gpu_temp_slope_5m,
    b.gpu_power_mean_15m,
    b.flow_mean_15m,
    b.flow_std_15m,
    100.0 * (b.flow_mean_60m - b.flow_lpm) / NULLIF(b.flow_mean_60m, 0)         AS flow_drop_pct_60m,
    b.inlet_pressure_mean_15m,
    (b.inlet_pressure_kpa - b.inlet_pressure_lag5) / 5.0                        AS inlet_pressure_slope_5m,
    b.pump_rpm_mean_15m,
    b.pump_power_w / NULLIF(b.pump_rpm, 0)                                      AS pump_power_per_rpm,
    b.vibration_mean_15m,
    b.leak_sensor_any_15m,
    b.throttle_event                                                            AS is_throttling_now,
    b.thr_fut15                                                                 AS label_throttle_15m,
    b.anom_fut60                                                                AS label_anomaly_60m
FROM base b
WHERE b.rn > 60 AND b.n_fut60 = 60;

COMMIT;

ANALYZE ml_features_cdu;
