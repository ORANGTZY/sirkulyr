// High-concurrency CLI load tester for the Sirkulyr Go Ingestion Gateway.
//
// Example:
//   loadtest -url http://127.0.0.1:8080/api/v1/telemetry/ingest -requests 80 -concurrency 16
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"
)

type sampleOutcome struct {
	statusCode int
	latencyMS  float64
	err        bool
}

func buildPayload(seq int, anomalous bool) []byte {
	rackID := fmt.Sprintf("RACK-%03d", (seq%10)+1)
	gpuTemp := 72.4 + float64(seq%7)*0.5
	vib := 1.65
	inletP := 249.5
	leak := false
	if anomalous {
		gpuTemp = 86.4
		vib = 4.35
		inletP = 188.0
	}
	body, _ := json.Marshal(map[string]interface{}{
		"rack_id":             rackID,
		"gpu_model":           "NVIDIA GB200 NVL72",
		"rated_power_kw":      120.0,
		"supply_temp_c":       32.1,
		"return_temp_c":       41.4,
		"flow_lpm":            148.0,
		"pump_rpm":            3050.0,
		"pump_power_w":        2050.0,
		"pump_vibration_mm_s": vib,
		"inlet_pressure_kpa":  inletP,
		"outlet_pressure_kpa": 139.0,
		"gpu_temp_max_c":      gpuTemp,
		"gpu_power_kw":        112.0,
		"ambient_temp_c":      24.8,
		"leak_sensor":         leak,
	})
	return body
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(float64(len(sorted)-1) * p)
	return sorted[idx]
}

func main() {
	url := flag.String("url", "http://127.0.0.1:8080/api/v1/telemetry/ingest", "Gateway ingest endpoint URL")
	apiKey := flag.String("api-key", strings.TrimSpace(os.Getenv("GATEWAY_API_KEY")), "X-API-Key (defaults to $GATEWAY_API_KEY)")
	totalReqs := flag.Int("requests", 80, "Total HTTP requests to send")
	concurrency := flag.Int("concurrency", 16, "Number of concurrent sender goroutines")
	anomalyEvery := flag.Int("anomaly-every", 10, "Inject 1 anomalous CDU payload every N requests (0 disables)")
	flag.Parse()

	if *apiKey == "" {
		fmt.Fprintln(os.Stderr, "ERROR: provide -api-key or set GATEWAY_API_KEY environment variable")
		os.Exit(1)
	}
	if *totalReqs < 1 || *concurrency < 1 {
		fmt.Fprintln(os.Stderr, "ERROR: -requests and -concurrency must be >= 1")
		os.Exit(1)
	}

	client := &http.Client{
		Timeout: 20 * time.Second,
		Transport: &http.Transport{
			MaxIdleConns:        *concurrency * 2,
			MaxIdleConnsPerHost: *concurrency * 2,
		},
	}

	workCh := make(chan int, *totalReqs)
	for i := 0; i < *totalReqs; i++ {
		workCh <- i
	}
	close(workCh)

	results := make([]sampleOutcome, *totalReqs)
	var wg sync.WaitGroup
	startWall := time.Now()

	wg.Add(*concurrency)
	for w := 0; w < *concurrency; w++ {
		go func() {
			defer wg.Done()
			for idx := range workCh {
				isAnom := *anomalyEvery > 0 && (idx%*anomalyEvery == 0)
				payload := buildPayload(idx, isAnom)
				t0 := time.Now()
				req, err := http.NewRequest(http.MethodPost, *url, bytes.NewReader(payload))
				if err != nil {
					results[idx] = sampleOutcome{err: true}
					continue
				}
				req.Header.Set("Content-Type", "application/json")
				req.Header.Set("X-API-Key", *apiKey)

				resp, err := client.Do(req)
				lat := float64(time.Since(t0).Microseconds()) / 1000.0
				if err != nil {
					results[idx] = sampleOutcome{latencyMS: lat, err: true}
					continue
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				results[idx] = sampleOutcome{statusCode: resp.StatusCode, latencyMS: lat}
			}
		}()
	}
	wg.Wait()
	wallSec := time.Since(startWall).Seconds()

	statusCounts := make(map[int]int)
	latencies := make([]float64, 0, *totalReqs)
	netErrors := 0
	for _, r := range results {
		if r.err {
			netErrors++
			continue
		}
		statusCounts[r.statusCode]++
		latencies = append(latencies, r.latencyMS)
	}
	sort.Float64s(latencies)

	rps := float64(*totalReqs) / wallSec
	fmt.Printf("=== Sirkulyr Go Gateway Load Test Report ===\n")
	fmt.Printf("Target URL   : %s\n", *url)
	fmt.Printf("Requests     : %d  | Concurrency: %d goroutines\n", *totalReqs, *concurrency)
	fmt.Printf("Wall Time    : %.3f s | Throughput : %.1f req/s\n", wallSec, rps)
	fmt.Printf("Status Codes : 200=%d  429=%d  401=%d  4xx/5xx_other=%d  net_errors=%d\n",
		statusCounts[200],
		statusCounts[429],
		statusCounts[401],
		*totalReqs-statusCounts[200]-statusCounts[429]-statusCounts[401]-netErrors,
		netErrors,
	)
	if len(latencies) > 0 {
		fmt.Printf("Latency (ms) : min=%.2f  p50=%.2f  p95=%.2f  p99=%.2f  max=%.2f\n",
			latencies[0],
			percentile(latencies, 0.50),
			percentile(latencies, 0.95),
			percentile(latencies, 0.99),
			latencies[len(latencies)-1],
		)
	}
}
