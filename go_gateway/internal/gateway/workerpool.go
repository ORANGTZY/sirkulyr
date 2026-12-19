package gateway

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

// UpstreamJob represents a validated HTTP request dispatched onto the worker pool.
type UpstreamJob struct {
	Ctx         context.Context
	Method      string
	BackendPath string
	RawQuery    string
	Body        []byte
	RequestID   string
	ResultCh    chan UpstreamResult
}

type UpstreamResult struct {
	StatusCode  int
	ContentType string
	Body        []byte
	Err         error
}

// WorkerPool bounds concurrent upstream inference calls to FastAPI using a fixed pool of goroutines.
type WorkerPool struct {
	backendURL    string
	internalToken string
	client        *http.Client
	jobs          chan UpstreamJob
	wg            sync.WaitGroup
	closed        atomic.Bool

	inFlight      atomic.Int64
	processed     atomic.Uint64
	upstreamErrs  atomic.Uint64
	queueRejected atomic.Uint64
}

func NewWorkerPool(workers int, backendURL, internalToken string) *WorkerPool {
	queueCap := workers * 16
	if queueCap < 64 {
		queueCap = 64
	}
	transport := &http.Transport{
		MaxIdleConns:        workers * 4,
		MaxIdleConnsPerHost: workers * 4,
		IdleConnTimeout:     90 * time.Second,
	}
	wp := &WorkerPool{
		backendURL:    backendURL,
		internalToken: internalToken,
		client: &http.Client{
			Transport: transport,
			Timeout:   70 * time.Second,
		},
		jobs: make(chan UpstreamJob, queueCap),
	}

	wp.wg.Add(workers)
	for i := 0; i < workers; i++ {
		go wp.workerLoop()
	}
	return wp
}

func (wp *WorkerPool) workerLoop() {
	defer wp.wg.Done()
	for job := range wp.jobs {
		wp.inFlight.Add(1)
		res := wp.executeUpstream(job)
		wp.inFlight.Add(-1)
		if res.Err != nil || res.StatusCode >= 500 {
			wp.upstreamErrs.Add(1)
		} else {
			wp.processed.Add(1)
		}
		job.ResultCh <- res
	}
}

func (wp *WorkerPool) executeUpstream(job UpstreamJob) UpstreamResult {
	target := wp.backendURL + job.BackendPath
	if job.RawQuery != "" {
		target += "?" + job.RawQuery
	}

	var bodyReader io.Reader
	if len(job.Body) > 0 {
		bodyReader = bytes.NewReader(job.Body)
	}

	req, err := http.NewRequestWithContext(job.Ctx, job.Method, target, bodyReader)
	if err != nil {
		return UpstreamResult{Err: err}
	}
	if len(job.Body) > 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("X-Internal-Token", wp.internalToken)
	if job.RequestID != "" {
		req.Header.Set("X-Request-ID", job.RequestID)
	}

	resp, err := wp.client.Do(req)
	if err != nil {
		return UpstreamResult{Err: err}
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return UpstreamResult{Err: err}
	}
	ct := resp.Header.Get("Content-Type")
	if ct == "" {
		ct = "application/json"
	}
	return UpstreamResult{
		StatusCode:  resp.StatusCode,
		ContentType: ct,
		Body:        respBytes,
	}
}

func (wp *WorkerPool) Submit(ctx context.Context, method, backendPath, rawQuery string, body []byte, reqID string) (UpstreamResult, error) {
	if wp.closed.Load() {
		return UpstreamResult{}, fmt.Errorf("worker pool is shutting down")
	}
	resCh := make(chan UpstreamResult, 1)
	job := UpstreamJob{
		Ctx:         ctx,
		Method:      method,
		BackendPath: backendPath,
		RawQuery:    rawQuery,
		Body:        body,
		RequestID:   reqID,
		ResultCh:    resCh,
	}

	select {
	case wp.jobs <- job:
	case <-ctx.Done():
		wp.queueRejected.Add(1)
		return UpstreamResult{}, ctx.Err()
	default:
		// Wait briefly for backpressure relief before rejecting
		timer := time.NewTimer(2 * time.Second)
		defer timer.Stop()
		select {
		case wp.jobs <- job:
		case <-timer.C:
			wp.queueRejected.Add(1)
			return UpstreamResult{}, fmt.Errorf("worker pool queue saturated")
		case <-ctx.Done():
			wp.queueRejected.Add(1)
			return UpstreamResult{}, ctx.Err()
		}
	}

	select {
	case res := <-resCh:
		return res, res.Err
	case <-ctx.Done():
		return UpstreamResult{}, ctx.Err()
	}
}

func (wp *WorkerPool) Close() {
	if wp.closed.CompareAndSwap(false, true) {
		close(wp.jobs)
	}
	wp.wg.Wait()
}

type PoolStats struct {
	InFlight      int64  `json:"in_flight"`
	Processed     uint64 `json:"processed"`
	UpstreamErrs  uint64 `json:"upstream_errors"`
	QueueRejected uint64 `json:"queue_rejected"`
}

func (wp *WorkerPool) Stats() PoolStats {
	return PoolStats{
		InFlight:      wp.inFlight.Load(),
		Processed:     wp.processed.Load(),
		UpstreamErrs:  wp.upstreamErrs.Load(),
		QueueRejected: wp.queueRejected.Load(),
	}
}
