package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// AlertPayload mirrors FastAPI's AlertCreateRequest for async DB persistence and webhook dispatch.
type AlertPayload struct {
	IncidentID    string                 `json:"incident_id"`
	RackID        string                 `json:"rack_id"`
	Severity      string                 `json:"severity"`
	AlertType     string                 `json:"alert_type"`
	Summary       string                 `json:"summary"`
	Payload       map[string]interface{} `json:"payload"`
	DispatchedVia string                 `json:"dispatched_via"`
}

// AlertDispatcher processes critical CDU/GPU alerts asynchronously off the hot HTTP path.
type AlertDispatcher struct {
	backendURL    string
	internalToken string
	webhookURL    string
	client        *http.Client
	logger        *slog.Logger
	queue         chan AlertPayload
	wg            sync.WaitGroup
	closed        atomic.Bool

	enqueued   atomic.Uint64
	dispatched atomic.Uint64
	dropped    atomic.Uint64
}

func NewAlertDispatcher(backendURL, internalToken, webhookURL string, logger *slog.Logger) *AlertDispatcher {
	ad := &AlertDispatcher{
		backendURL:    backendURL,
		internalToken: internalToken,
		webhookURL:    strings.TrimSpace(webhookURL),
		client:        &http.Client{Timeout: 5 * time.Second},
		logger:        logger,
		queue:         make(chan AlertPayload, 512),
	}
	workers := 2
	ad.wg.Add(workers)
	for i := 0; i < workers; i++ {
		go ad.loop()
	}
	return ad
}

// Enqueue submits an alert non-blockingly so inference latency is never delayed by alert I/O.
func (ad *AlertDispatcher) Enqueue(alert AlertPayload) {
	if ad.closed.Load() {
		ad.dropped.Add(1)
		return
	}
	if alert.DispatchedVia == "" {
		if ad.webhookURL != "" {
			alert.DispatchedVia = "structured_log+db+webhook"
		} else {
			alert.DispatchedVia = "structured_log+db"
		}
	}
	select {
	case ad.queue <- alert:
		ad.enqueued.Add(1)
	default:
		ad.dropped.Add(1)
		ad.logger.Warn("async_alert_queue_full", "incident_id", alert.IncidentID, "rack_id", alert.RackID)
	}
}

func (ad *AlertDispatcher) loop() {
	defer ad.wg.Done()
	for alert := range ad.queue {
		ad.dispatchOne(alert)
		ad.dispatched.Add(1)
	}
}

func (ad *AlertDispatcher) dispatchOne(alert AlertPayload) {
	ad.logger.Warn(
		"cdu_thermal_or_hydraulic_alert",
		"incident_id", alert.IncidentID,
		"rack_id", alert.RackID,
		"severity", alert.Severity,
		"alert_type", alert.AlertType,
		"summary", alert.Summary,
		"dispatched_via", alert.DispatchedVia,
	)

	raw, err := json.Marshal(alert)
	if err != nil {
		return
	}

	ctxDB, cancelDB := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancelDB()
	reqDB, err := http.NewRequestWithContext(ctxDB, http.MethodPost, ad.backendURL+"/internal/alerts", bytes.NewReader(raw))
	if err == nil {
		reqDB.Header.Set("Content-Type", "application/json")
		reqDB.Header.Set("X-Internal-Token", ad.internalToken)
		if resp, errDo := ad.client.Do(reqDB); errDo == nil {
			resp.Body.Close()
		} else {
			ad.logger.Error("alert_db_persist_failed", "incident_id", alert.IncidentID, "err", errDo.Error())
		}
	}

	if ad.webhookURL != "" && (strings.HasPrefix(ad.webhookURL, "http://") || strings.HasPrefix(ad.webhookURL, "https://")) {
		ctxWH, cancelWH := context.WithTimeout(context.Background(), 4*time.Second)
		defer cancelWH()
		reqWH, errWH := http.NewRequestWithContext(ctxWH, http.MethodPost, ad.webhookURL, bytes.NewReader(raw))
		if errWH == nil {
			reqWH.Header.Set("Content-Type", "application/json")
			if respWH, errDo := ad.client.Do(reqWH); errDo == nil {
				respWH.Body.Close()
			} else {
				ad.logger.Error("alert_webhook_failed", "incident_id", alert.IncidentID, "err", errDo.Error())
			}
		}
	}
}

func (ad *AlertDispatcher) Close() {
	if ad.closed.CompareAndSwap(false, true) {
		close(ad.queue)
	}
	ad.wg.Wait()
}

type AlertStats struct {
	Enqueued   uint64 `json:"enqueued"`
	Dispatched uint64 `json:"dispatched"`
	Dropped    uint64 `json:"dropped"`
}

func (ad *AlertDispatcher) Stats() AlertStats {
	return AlertStats{
		Enqueued:   ad.enqueued.Load(),
		Dispatched: ad.dispatched.Load(),
		Dropped:    ad.dropped.Load(),
	}
}
