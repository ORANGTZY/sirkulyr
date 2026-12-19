package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"sirkulyr/go_gateway/internal/gateway"
)

func main() {
	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	cfg, err := gateway.LoadConfigFromEnv()
	if err != nil {
		logger.Error("gateway_config_error", "err", err.Error())
		os.Exit(1)
	}

	gw := gateway.NewGatewayServer(cfg, logger)
	srv := &http.Server{
		Addr:              ":" + cfg.Port,
		Handler:           gw.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      75 * time.Second,
		IdleTimeout:       90 * time.Second,
	}

	go func() {
		logger.Info(
			"sirkulyr_go_gateway_listening",
			"addr", srv.Addr,
			"backend_url", cfg.BackendURL,
			"workers", cfg.WorkerCount,
			"rps", cfg.RateLimitRPS,
			"burst", cfg.RateLimitBurst,
		)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Error("http_server_failed", "err", err.Error())
			os.Exit(1)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop

	logger.Info("sirkulyr_go_gateway_shutting_down")
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
	gw.Close()
	logger.Info("sirkulyr_go_gateway_stopped")
}
