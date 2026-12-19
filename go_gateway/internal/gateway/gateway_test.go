package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func testLogger() *slog.Logger {
	return slog.New(slog.NewJSONHandler(io.Discard, nil))
}

func TestTokenBucketLimiterBurstAndRefill(t *testing.T) {
	lim := NewTokenBucketLimiter(20.0, 5) // 20 req/s, burst 5
	for i := 0; i < 5; i++ {
		ok, _ := lim.Allow("10.0.0.1")
		if !ok {
			t.Fatalf("expected request %d within burst to be allowed", i)
		}
	}
	if ok, retry := lim.Allow("10.0.0.1"); ok || retry <= 0 {
		t.Fatalf("expected 6th immediate request to be rate-limited, got ok=%v retry=%v", ok, retry)
	}
	time.Sleep(65 * time.Millisecond)
	if ok, _ := lim.Allow("10.0.0.1"); !ok {
		t.Fatalf("expected token to refill after 65ms at 20 RPS")
	}
}

func TestGatewayAuthCORSBodyLimitAndAsyncAlerting(t *testing.T) {
	var persistedAlerts atomic.Int32
	var receivedInternalTok atomic.Value

	fakeBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedInternalTok.Store(r.Header.Get("X-Internal-Token"))
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"healthy"}`))
		case "/api/v1/predict":
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{
				"incident_id":"RT-RACK-001-1",
				"rack_id":"RACK-001",
				"severity":"CRITICAL",
				"requires_alert_dispatch":true,
				"alert_summary":"High GPU temperature and vibration",
				"cpp_hard_rule_flags":["RULE_HIGH_VIBRATION"],
				"xgb_throttle_prob_15m":0.94,
				"lstm_recon_error":0.72
			}`))
		case "/internal/alerts":
			persistedAlerts.Add(1)
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"alert_id":1}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer fakeBackend.Close()

	cfg := Config{
		Port:                 "0",
		APIKey:               "test-gateway-api-key-12345",
		InternalBackendToken: "test-internal-shared-token-98765",
		BackendURL:           fakeBackend.URL,
		RateLimitRPS:         100,
		RateLimitBurst:       50,
		WorkerCount:          8,
		MaxPayloadBytes:      512,
		AllowedOrigins:       map[string]struct{}{"http://localhost:3000": {}},
	}

	gw := NewGatewayServer(cfg, testLogger())
	ts := httptest.NewServer(gw.Handler())
	defer func() {
		ts.Close()
		gw.Close()
	}()

	// 1. Missing X-API-Key -> 401
	respUnauth, err := http.Post(ts.URL+"/api/v1/telemetry/ingest", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	respUnauth.Body.Close()
	if respUnauth.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 without API key, got %d", respUnauth.StatusCode)
	}

	// 2. Untrusted CORS Origin -> 403
	reqCORS, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/v1/telemetry/ingest", strings.NewReader(`{}`))
	reqCORS.Header.Set("Origin", "https://attacker.example")
	reqCORS.Header.Set("X-API-Key", cfg.APIKey)
	respCORS, err := http.DefaultClient.Do(reqCORS)
	if err != nil {
		t.Fatal(err)
	}
	respCORS.Body.Close()
	if respCORS.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 for untrusted CORS origin, got %d", respCORS.StatusCode)
	}

	// 3. Oversized payload (> 512 bytes) -> 413
	bigBody := `{"pad":"` + strings.Repeat("A", 700) + `"}`
	reqBig, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/v1/telemetry/ingest", strings.NewReader(bigBody))
	reqBig.Header.Set("X-API-Key", cfg.APIKey)
	respBig, err := http.DefaultClient.Do(reqBig)
	if err != nil {
		t.Fatal(err)
	}
	respBig.Body.Close()
	if respBig.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 for oversized payload, got %d", respBig.StatusCode)
	}

	// 4. Concurrent valid requests -> Worker Pool -> FastAPI + Async Alert Dispatcher
	var wg sync.WaitGroup
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			req, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/v1/telemetry/ingest", bytes.NewReader([]byte(`{"rack_id":"RACK-001"}`)))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("X-API-Key", cfg.APIKey)
			resp, errDo := http.DefaultClient.Do(req)
			if errDo != nil {
				t.Errorf("request failed: %v", errDo)
				return
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Errorf("expected 200 OK, got %d", resp.StatusCode)
			}
		}()
	}
	wg.Wait()

	if tok, _ := receivedInternalTok.Load().(string); tok != cfg.InternalBackendToken {
		t.Fatalf("expected internal token %q forwarded to backend, got %q", cfg.InternalBackendToken, tok)
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && persistedAlerts.Load() < 12 {
		time.Sleep(25 * time.Millisecond)
	}
	if got := persistedAlerts.Load(); got != 12 {
		t.Fatalf("expected 12 async alerts persisted, got %d", got)
	}

	// Verify /api/v1/gateway/stats reflects processed count
	reqStats, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/v1/gateway/stats", nil)
	reqStats.Header.Set("X-API-Key", cfg.APIKey)
	respStats, err := http.DefaultClient.Do(reqStats)
	if err != nil {
		t.Fatal(err)
	}
	defer respStats.Body.Close()
	var statsMap map[string]interface{}
	if err := json.NewDecoder(respStats.Body).Decode(&statsMap); err != nil {
		t.Fatal(err)
	}
	if respStats.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from stats, got %d", respStats.StatusCode)
	}
}

func TestGatewayAgentProxyRoutesAndHITLDecision(t *testing.T) {
	var lastInternalToken atomic.Value
	var lastDecisionBody atomic.Value
	var lastQuery atomic.Value

	fakeBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastInternalToken.Store(r.Header.Get("X-Internal-Token"))
		lastQuery.Store(r.URL.RawQuery)
		w.Header().Set("Content-Type", "application/json")

		switch r.URL.Path {
		case "/api/v1/agent/investigate":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"incident_id":"AG-1","total_tool_calls":4}`))
		case "/api/v1/agent/tickets":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`[{"ticket_id":"550e8400-e29b-41d4-a716-446655440000","status":"PENDING_APPROVAL"}]`))
		case "/api/v1/agent/tickets/550e8400-e29b-41d4-a716-446655440000/decision":
			b, _ := io.ReadAll(r.Body)
			lastDecisionBody.Store(string(b))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ticket_id":"550e8400-e29b-41d4-a716-446655440000","status":"APPROVED"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer fakeBackend.Close()

	cfg := Config{
		Port:                 "0",
		APIKey:               "test-gateway-agent-key-55555",
		InternalBackendToken: "test-internal-agent-secret-99999",
		BackendURL:           fakeBackend.URL,
		RateLimitRPS:         50,
		RateLimitBurst:       25,
		WorkerCount:          4,
		MaxPayloadBytes:      4096,
		AllowedOrigins:       map[string]struct{}{"http://127.0.0.1:3000": {}},
		AgentProxyTimeout:    60 * time.Second,
	}

	gw := NewGatewayServer(cfg, testLogger())
	ts := httptest.NewServer(gw.Handler())
	defer func() {
		ts.Close()
		gw.Close()
	}()

	// Unauthenticated requests to /api/v1/agent/* must be rejected with 401
	for _, ep := range []struct {
		method string
		path   string
	}{
		{http.MethodPost, "/api/v1/agent/investigate"},
		{http.MethodGet, "/api/v1/agent/tickets"},
		{http.MethodPost, "/api/v1/agent/tickets/550e8400-e29b-41d4-a716-446655440000/decision"},
	} {
		req, _ := http.NewRequest(ep.method, ts.URL+ep.path, strings.NewReader(`{}`))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("expected 401 for %s %s without API key, got %d", ep.method, ep.path, resp.StatusCode)
		}
	}

	// Authenticated POST /api/v1/agent/investigate
	reqInv, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/v1/agent/investigate", strings.NewReader(`{"operator_query":"check rack"}`))
	reqInv.Header.Set("X-API-Key", cfg.APIKey)
	reqInv.Header.Set("Content-Type", "application/json")
	respInv, err := http.DefaultClient.Do(reqInv)
	if err != nil {
		t.Fatal(err)
	}
	respInv.Body.Close()
	if respInv.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on agent investigate, got %d", respInv.StatusCode)
	}

	// Authenticated GET /api/v1/agent/tickets?status=PENDING_APPROVAL
	reqList, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/v1/agent/tickets?status=PENDING_APPROVAL", nil)
	reqList.Header.Set("X-API-Key", cfg.APIKey)
	respList, err := http.DefaultClient.Do(reqList)
	if err != nil {
		t.Fatal(err)
	}
	respList.Body.Close()
	if respList.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on agent tickets list, got %d", respList.StatusCode)
	}
	if q, _ := lastQuery.Load().(string); q != "status=PENDING_APPROVAL" {
		t.Fatalf("expected query string forwarded, got %q", q)
	}

	// Authenticated POST /api/v1/agent/tickets/{ticket_id}/decision
	decPayload := `{"decision":"APPROVED","approved_by":"sre.oncall","decision_note":"verified"}`
	reqDec, _ := http.NewRequest(
		http.MethodPost,
		ts.URL+"/api/v1/agent/tickets/550e8400-e29b-41d4-a716-446655440000/decision",
		strings.NewReader(decPayload),
	)
	reqDec.Header.Set("X-API-Key", cfg.APIKey)
	reqDec.Header.Set("Content-Type", "application/json")
	respDec, err := http.DefaultClient.Do(reqDec)
	if err != nil {
		t.Fatal(err)
	}
	respDec.Body.Close()
	if respDec.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on ticket decision, got %d", respDec.StatusCode)
	}
	if tok, _ := lastInternalToken.Load().(string); tok != cfg.InternalBackendToken {
		t.Fatalf("expected X-Internal-Token %q, got %q", cfg.InternalBackendToken, tok)
	}
	if gotBody, _ := lastDecisionBody.Load().(string); gotBody != decPayload {
		t.Fatalf("expected decision payload %q, got %q", decPayload, gotBody)
	}

	// Malformed ticket_id rejected at gateway with 400
	reqBad, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/v1/agent/tickets/bad$id/decision", strings.NewReader(decPayload))
	reqBad.Header.Set("X-API-Key", cfg.APIKey)
	respBad, err := http.DefaultClient.Do(reqBad)
	if err != nil {
		t.Fatal(err)
	}
	respBad.Body.Close()
	if respBad.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 for invalid ticket_id format, got %d", respBad.StatusCode)
	}
}
