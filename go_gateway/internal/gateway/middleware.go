package gateway

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
)

func writeJSONError(w http.ResponseWriter, statusCode int, detail string, reqID string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(statusCode)
	_ = json.NewEncoder(w).Encode(map[string]string{
		"detail":     detail,
		"request_id": reqID,
	})
}

func newRequestID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "req-fallback"
	}
	return hex.EncodeToString(b[:])
}

func clientIP(r *http.Request) string {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil || host == "" {
		return r.RemoteAddr
	}
	return host
}

// SecurityHeadersAndCORS applies defensive headers and strict explicit-origin CORS checks.
func SecurityHeadersAndCORS(allowedOrigins map[string]struct{}, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqID := strings.TrimSpace(r.Header.Get("X-Request-ID"))
		if reqID == "" {
			reqID = newRequestID()
		}
		w.Header().Set("X-Request-ID", reqID)
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "DENY")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Referrer-Policy", "no-referrer")

		origin := strings.TrimSpace(r.Header.Get("Origin"))
		if origin != "" {
			if _, ok := allowedOrigins[origin]; !ok {
				writeJSONError(w, http.StatusForbidden, "CORS origin is not permitted.", reqID)
				return
			}
			w.Header().Set("Access-Control-Allow-Origin", origin)
			w.Header().Set("Vary", "Origin")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type, X-API-Key, X-Request-ID")
		}

		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// RequireAPIKeyAndRateLimit enforces constant-time X-API-Key validation and Token Bucket rate limiting.
func RequireAPIKeyAndRateLimit(expectedKey string, limiter *TokenBucketLimiter, next http.HandlerFunc) http.HandlerFunc {
	expectedBytes := []byte(expectedKey)
	return func(w http.ResponseWriter, r *http.Request) {
		reqID := w.Header().Get("X-Request-ID")
		provided := strings.TrimSpace(r.Header.Get("X-API-Key"))
		if len(provided) != len(expectedBytes) || subtle.ConstantTimeCompare([]byte(provided), expectedBytes) != 1 {
			writeJSONError(w, http.StatusUnauthorized, "Invalid or missing X-API-Key.", reqID)
			return
		}

		ok, retrySec := limiter.Allow(clientIP(r))
		if !ok {
			w.Header().Set("Retry-After", fmt.Sprintf("%.2f", retrySec))
			writeJSONError(w, http.StatusTooManyRequests, "Rate limit exceeded (Token Bucket).", reqID)
			return
		}
		next(w, r)
	}
}

// ReadBoundedBody reads the HTTP request body up to maxBytes, returning 413 if exceeded.
func ReadBoundedBody(w http.ResponseWriter, r *http.Request, maxBytes int64) ([]byte, bool) {
	reqID := w.Header().Get("X-Request-ID")
	if r.ContentLength > maxBytes {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "Request payload exceeds maximum allowed size.", reqID)
		return nil, false
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
	defer r.Body.Close()

	body, err := io.ReadAll(r.Body)
	if err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "Request payload exceeds maximum allowed size.", reqID)
			return nil, false
		}
		writeJSONError(w, http.StatusBadRequest, "Malformed request body.", reqID)
		return nil, false
	}
	return body, true
}
