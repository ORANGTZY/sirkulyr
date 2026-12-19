package gateway

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
)

// Config holds runtime configuration loaded strictly from environment variables.
type Config struct {
	Port                 string
	APIKey               string
	InternalBackendToken string
	BackendURL           string
	RateLimitRPS         float64
	RateLimitBurst       int
	WorkerCount          int
	MaxPayloadBytes      int64
	AllowedOrigins       map[string]struct{}
	AlertWebhookURL      string
	AgentProxyTimeout    time.Duration
}

func LoadConfigFromEnv() (Config, error) {
	port := envOrDefault("GATEWAY_PORT", "8080")
	apiKey := strings.TrimSpace(os.Getenv("GATEWAY_API_KEY"))
	internalToken := strings.TrimSpace(os.Getenv("INTERNAL_BACKEND_TOKEN"))
	backendURL := strings.TrimRight(envOrDefault("BACKEND_URL", "http://backend:8000"), "/")

	if isPlaceholder(apiKey) {
		return Config{}, errors.New("GATEWAY_API_KEY is missing or still set to a placeholder")
	}
	if isPlaceholder(internalToken) {
		return Config{}, errors.New("INTERNAL_BACKEND_TOKEN is missing or still set to a placeholder")
	}

	rps, err := strconv.ParseFloat(envOrDefault("GATEWAY_RATE_LIMIT_RPS", "50"), 64)
	if err != nil || rps <= 0 {
		return Config{}, fmt.Errorf("invalid GATEWAY_RATE_LIMIT_RPS: %v", err)
	}
	burst, err := strconv.Atoi(envOrDefault("GATEWAY_RATE_LIMIT_BURST", "100"))
	if err != nil || burst <= 0 {
		return Config{}, fmt.Errorf("invalid GATEWAY_RATE_LIMIT_BURST: %v", err)
	}
	workers, err := strconv.Atoi(envOrDefault("GATEWAY_WORKER_COUNT", "16"))
	if err != nil || workers <= 0 {
		return Config{}, fmt.Errorf("invalid GATEWAY_WORKER_COUNT: %v", err)
	}
	maxBytes, err := strconv.ParseInt(envOrDefault("MAX_PAYLOAD_BYTES", "65536"), 10, 64)
	if err != nil || maxBytes <= 0 {
		return Config{}, fmt.Errorf("invalid MAX_PAYLOAD_BYTES: %v", err)
	}
	agentTimeoutSec, err := strconv.Atoi(envOrDefault("AGENT_PROXY_TIMEOUT_SECONDS", "60"))
	if err != nil || agentTimeoutSec <= 0 {
		return Config{}, fmt.Errorf("invalid AGENT_PROXY_TIMEOUT_SECONDS: %v", err)
	}

	rawOrigins := envOrDefault(
		"CORS_ALLOWED_ORIGINS",
		"http://localhost:3000,http://localhost:8501,http://127.0.0.1:3000,http://127.0.0.1:8501",
	)
	origins := make(map[string]struct{})
	for _, part := range strings.Split(rawOrigins, ",") {
		o := strings.TrimSpace(part)
		if o == "" {
			continue
		}
		if o == "*" {
			return Config{}, errors.New("wildcard '*' is forbidden in CORS_ALLOWED_ORIGINS")
		}
		origins[o] = struct{}{}
	}

	return Config{
		Port:                 port,
		APIKey:               apiKey,
		InternalBackendToken: internalToken,
		BackendURL:           backendURL,
		RateLimitRPS:         rps,
		RateLimitBurst:       burst,
		WorkerCount:          workers,
		MaxPayloadBytes:      maxBytes,
		AllowedOrigins:       origins,
		AlertWebhookURL:      strings.TrimSpace(os.Getenv("ALERT_WEBHOOK_URL")),
		AgentProxyTimeout:    time.Duration(agentTimeoutSec) * time.Second,
	}, nil
}

func envOrDefault(key, fallback string) string {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	return v
}

func isPlaceholder(val string) bool {
	if val == "" {
		return true
	}
	low := strings.ToLower(val)
	return strings.HasPrefix(low, "change_me") || strings.HasPrefix(low, "your_")
}
