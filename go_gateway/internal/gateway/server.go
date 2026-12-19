package gateway

import (
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"regexp"
	"time"
)

var validTicketIDPattern = regexp.MustCompile(`^[A-Za-z0-9-]{8,40}$`)

type GatewayServer struct {
	cfg     Config
	limiter *TokenBucketLimiter
	pool    *WorkerPool
	alerter *AlertDispatcher
	logger  *slog.Logger
	handler http.Handler
}

func NewGatewayServer(cfg Config, logger *slog.Logger) *GatewayServer {
	s := &GatewayServer{
		cfg:     cfg,
		limiter: NewTokenBucketLimiter(cfg.RateLimitRPS, cfg.RateLimitBurst),
		pool:    NewWorkerPool(cfg.WorkerCount, cfg.BackendURL, cfg.InternalBackendToken),
		alerter: NewAlertDispatcher(cfg.BackendURL, cfg.InternalBackendToken, cfg.AlertWebhookURL, logger),
		logger:  logger,
	}

	agentTimeout := cfg.AgentProxyTimeout
	if agentTimeout <= 0 {
		agentTimeout = 60 * time.Second
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /api/v1/health", s.handleHealth)
	mux.HandleFunc("POST /api/v1/telemetry/ingest", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.handleIngestSingle))
	mux.HandleFunc("POST /api/v1/telemetry/batch", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.handleIngestBatch))
	mux.HandleFunc("POST /api/v1/guardrails/drift", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.proxyPOST("/api/v1/guardrails/drift")))
	mux.HandleFunc("POST /api/v1/copilot/diagnose", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.proxyPOST("/api/v1/copilot/diagnose")))
	mux.HandleFunc("POST /api/v1/investigate", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.proxyPOST("/api/v1/investigate")))
	mux.HandleFunc("POST /api/v1/agent/investigate", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.proxyPOSTWithTimeout("/api/v1/agent/investigate", agentTimeout)))
	mux.HandleFunc("GET /api/v1/agent/tickets", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.proxyGET("/api/v1/agent/tickets")))
	mux.HandleFunc("POST /api/v1/agent/tickets/{ticket_id}/decision", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.handleTicketDecision))
	mux.HandleFunc("GET /api/v1/racks", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.proxyGET("/api/v1/racks")))
	mux.HandleFunc("GET /api/v1/alerts", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.proxyGET("/api/v1/alerts")))
	mux.HandleFunc("GET /api/v1/gateway/stats", RequireAPIKeyAndRateLimit(cfg.APIKey, s.limiter, s.handleStats))

	s.handler = SecurityHeadersAndCORS(cfg.AllowedOrigins, mux)
	return s
}

func (s *GatewayServer) Handler() http.Handler {
	return s.handler
}

func (s *GatewayServer) Close() {
	s.pool.Close()
	s.alerter.Close()
}

func (s *GatewayServer) handleHealth(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()

	res, err := s.pool.Submit(ctx, http.MethodGet, "/health", "", nil, w.Header().Get("X-Request-ID"))
	backendOK := err == nil && res.StatusCode == http.StatusOK
	statusStr := "healthy"
	code := http.StatusOK
	if !backendOK {
		statusStr = "degraded"
		code = http.StatusServiceUnavailable
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]interface{}{
		"gateway":          "healthy",
		"backend_reachable": backendOK,
		"status":           statusStr,
		"workers":          s.cfg.WorkerCount,
	})
}

func (s *GatewayServer) handleStats(w http.ResponseWriter, r *http.Request) {
	allowed, rejected := s.limiter.Stats()
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(map[string]interface{}{
		"worker_pool": s.pool.Stats(),
		"rate_limiter": map[string]interface{}{
			"rps":      s.cfg.RateLimitRPS,
			"burst":    s.cfg.RateLimitBurst,
			"allowed":  allowed,
			"rejected": rejected,
		},
		"alert_dispatcher": s.alerter.Stats(),
	})
}

type backendInferencePreview struct {
	IncidentID            string   `json:"incident_id"`
	RackID                string   `json:"rack_id"`
	Severity              string   `json:"severity"`
	RequiresAlertDispatch bool     `json:"requires_alert_dispatch"`
	AlertSummary          string   `json:"alert_summary"`
	ThrottleAlert         bool     `json:"throttle_alert"`
	AnomalyAlert          bool     `json:"anomaly_alert"`
	HardRules             []string `json:"cpp_hard_rule_flags"`
	ThrottleProb          float64  `json:"xgb_throttle_prob_15m"`
	ReconErr              float64  `json:"lstm_recon_error"`
}

type backendBatchPreview struct {
	Results []backendInferencePreview `json:"results"`
}

func (s *GatewayServer) maybeDispatchAlert(p backendInferencePreview) {
	if !p.RequiresAlertDispatch {
		return
	}
	alertType := "HYBRID_THERMAL_ANOMALY"
	if len(p.HardRules) > 0 {
		alertType = p.HardRules[0]
	} else if p.ThrottleAlert {
		alertType = "XGB_THROTTLE_EARLY_WARNING"
	} else if p.AnomalyAlert {
		alertType = "LSTM_AE_ANOMALY"
	}
	summary := p.AlertSummary
	if summary == "" {
		summary = "CDU anomaly or thermal-throttling threshold exceeded on " + p.RackID
	}
	s.alerter.Enqueue(AlertPayload{
		IncidentID: p.IncidentID,
		RackID:     p.RackID,
		Severity:   p.Severity,
		AlertType:  alertType,
		Summary:    summary,
		Payload: map[string]interface{}{
			"xgb_throttle_prob_15m": p.ThrottleProb,
			"lstm_recon_error":      p.ReconErr,
			"cpp_hard_rule_flags":   p.HardRules,
		},
	})
}

func (s *GatewayServer) handleIngestSingle(w http.ResponseWriter, r *http.Request) {
	reqID := w.Header().Get("X-Request-ID")
	body, ok := ReadBoundedBody(w, r, s.cfg.MaxPayloadBytes)
	if !ok {
		return
	}

	res, err := s.pool.Submit(r.Context(), http.MethodPost, "/api/v1/predict", "", body, reqID)
	if err != nil {
		s.logger.Error("upstream_predict_error", "request_id", reqID, "err", err.Error())
		writeJSONError(w, http.StatusBadGateway, "Upstream inference service unavailable.", reqID)
		return
	}

	if res.StatusCode == http.StatusOK {
		var preview backendInferencePreview
		if err := json.Unmarshal(res.Body, &preview); err == nil {
			s.maybeDispatchAlert(preview)
		}
	}

	w.Header().Set("Content-Type", res.ContentType)
	w.WriteHeader(res.StatusCode)
	_, _ = w.Write(res.Body)
}

func (s *GatewayServer) handleIngestBatch(w http.ResponseWriter, r *http.Request) {
	reqID := w.Header().Get("X-Request-ID")
	body, ok := ReadBoundedBody(w, r, s.cfg.MaxPayloadBytes*4)
	if !ok {
		return
	}

	res, err := s.pool.Submit(r.Context(), http.MethodPost, "/api/v1/predict/batch", "", body, reqID)
	if err != nil {
		s.logger.Error("upstream_batch_error", "request_id", reqID, "err", err.Error())
		writeJSONError(w, http.StatusBadGateway, "Upstream inference service unavailable.", reqID)
		return
	}

	if res.StatusCode == http.StatusOK {
		var batch backendBatchPreview
		if err := json.Unmarshal(res.Body, &batch); err == nil {
			for _, item := range batch.Results {
				s.maybeDispatchAlert(item)
			}
		}
	}

	w.Header().Set("Content-Type", res.ContentType)
	w.WriteHeader(res.StatusCode)
	_, _ = w.Write(res.Body)
}

func (s *GatewayServer) proxyPOST(backendPath string) http.HandlerFunc {
	return s.proxyPOSTWithTimeout(backendPath, 45*time.Second)
}

func (s *GatewayServer) proxyPOSTWithTimeout(backendPath string, timeout time.Duration) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		reqID := w.Header().Get("X-Request-ID")
		body, ok := ReadBoundedBody(w, r, s.cfg.MaxPayloadBytes)
		if !ok {
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), timeout)
		defer cancel()

		res, err := s.pool.Submit(ctx, http.MethodPost, backendPath, r.URL.RawQuery, body, reqID)
		if err != nil {
			s.logger.Error("upstream_post_error", "path", backendPath, "request_id", reqID, "err", err.Error())
			writeJSONError(w, http.StatusBadGateway, "Upstream inference service unavailable.", reqID)
			return
		}
		w.Header().Set("Content-Type", res.ContentType)
		w.WriteHeader(res.StatusCode)
		_, _ = w.Write(res.Body)
	}
}

func (s *GatewayServer) handleTicketDecision(w http.ResponseWriter, r *http.Request) {
	reqID := w.Header().Get("X-Request-ID")
	ticketID := r.PathValue("ticket_id")
	if !validTicketIDPattern.MatchString(ticketID) {
		writeJSONError(w, http.StatusBadRequest, "Invalid ticket_id format.", reqID)
		return
	}
	body, ok := ReadBoundedBody(w, r, s.cfg.MaxPayloadBytes)
	if !ok {
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Second)
	defer cancel()

	backendPath := "/api/v1/agent/tickets/" + ticketID + "/decision"
	res, err := s.pool.Submit(ctx, http.MethodPost, backendPath, r.URL.RawQuery, body, reqID)
	if err != nil {
		s.logger.Error("upstream_ticket_decision_error", "ticket_id", ticketID, "request_id", reqID, "err", err.Error())
		writeJSONError(w, http.StatusBadGateway, "Upstream inference service unavailable.", reqID)
		return
	}
	w.Header().Set("Content-Type", res.ContentType)
	w.WriteHeader(res.StatusCode)
	_, _ = w.Write(res.Body)
}

func (s *GatewayServer) proxyGET(backendPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		reqID := w.Header().Get("X-Request-ID")
		res, err := s.pool.Submit(r.Context(), http.MethodGet, backendPath, r.URL.RawQuery, nil, reqID)
		if err != nil {
			s.logger.Error("upstream_get_error", "path", backendPath, "request_id", reqID, "err", err.Error())
			writeJSONError(w, http.StatusBadGateway, "Upstream inference service unavailable.", reqID)
			return
		}
		w.Header().Set("Content-Type", res.ContentType)
		w.WriteHeader(res.StatusCode)
		_, _ = w.Write(res.Body)
	}
}
