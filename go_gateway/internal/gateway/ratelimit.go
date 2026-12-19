package gateway

import (
	"math"
	"sync"
	"sync/atomic"
	"time"
)

type bucketState struct {
	tokens   float64
	lastTick time.Time
}

// TokenBucketLimiter implements a thread-safe per-client Token Bucket rate limiter
// with periodic eviction of idle client keys.
type TokenBucketLimiter struct {
	mu       sync.Mutex
	rps      float64
	burst    float64
	clients  map[string]*bucketState
	lastGC   time.Time
	allowed  atomic.Uint64
	rejected atomic.Uint64
}

func NewTokenBucketLimiter(rps float64, burst int) *TokenBucketLimiter {
	return &TokenBucketLimiter{
		rps:     rps,
		burst:   float64(burst),
		clients: make(map[string]*bucketState),
		lastGC:  time.Now(),
	}
}

// Allow consumes 1 token for clientKey if available; otherwise returns (false, retryAfterSeconds).
func (l *TokenBucketLimiter) Allow(clientKey string) (bool, float64) {
	now := time.Now()
	l.mu.Lock()
	defer l.mu.Unlock()

	if now.Sub(l.lastGC) > 2*time.Minute {
		for k, b := range l.clients {
			if now.Sub(b.lastTick) > 5*time.Minute {
				delete(l.clients, k)
			}
		}
		l.lastGC = now
	}

	b, exists := l.clients[clientKey]
	if !exists {
		b = &bucketState{tokens: l.burst, lastTick: now}
		l.clients[clientKey] = b
	} else {
		elapsed := now.Sub(b.lastTick).Seconds()
		if elapsed > 0 {
			b.tokens = math.Min(l.burst, b.tokens+elapsed*l.rps)
			b.lastTick = now
		}
	}

	if b.tokens >= 1.0 {
		b.tokens -= 1.0
		l.allowed.Add(1)
		return true, 0
	}

	deficit := 1.0 - b.tokens
	retrySec := math.Max(0.05, deficit/l.rps)
	l.rejected.Add(1)
	return false, retrySec
}

func (l *TokenBucketLimiter) Stats() (allowed uint64, rejected uint64) {
	return l.allowed.Load(), l.rejected.Load()
}
