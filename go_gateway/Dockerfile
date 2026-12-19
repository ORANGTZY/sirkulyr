# syntax=docker/dockerfile:1
# Multi-stage build for Sirkulyr Phase 4 Go High-Concurrency Ingestion Gateway & CLI Load Tester.
# Runs `go test` at build time and produces static binaries running as non-root UID 10001.

FROM golang:1.23-alpine AS builder

WORKDIR /src
COPY go_gateway/go.mod ./
COPY go_gateway/cmd ./cmd
COPY go_gateway/internal ./internal

# Verify all Go gateway unit tests pass before producing binaries
RUN CGO_ENABLED=0 go test -v ./...
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/gateway ./cmd/gateway \
    && CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/loadtest ./cmd/loadtest


# ------------------------------------------------------------------ Stage 2: Minimal Non-Root Runtime
FROM alpine:3.20 AS runtime

RUN apk add --no-cache ca-certificates wget \
    && addgroup -g 10001 -S sirkulyr \
    && adduser -u 10001 -S -G sirkulyr -H -s /sbin/nologin sirkulyr

WORKDIR /app
COPY --from=builder --chown=sirkulyr:sirkulyr /out/gateway /app/gateway
COPY --from=builder --chown=sirkulyr:sirkulyr /out/loadtest /app/loadtest

USER sirkulyr

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=4s --start-period=10s --retries=5 \
    CMD ["wget", "-qO-", "http://127.0.0.1:8080/health"]

ENTRYPOINT ["/app/gateway"]
