# syntax=docker/dockerfile:1
# Multi-stage non-root build for Sirkulyr Phase 5 React Operations Dashboard.
# Stage 1 builds static assets with Node 20; Stage 2 serves via nginx-unprivileged (UID 101).

FROM node:20-alpine AS builder

WORKDIR /build
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build


# ------------------------------------------------------------------ Stage 2: Non-Root Nginx Runtime
FROM nginxinc/nginx-unprivileged:1.27-alpine AS runtime

# Only substitute ${GATEWAY_UPSTREAM}, preserving Nginx runtime variables ($uri, $host, etc.)
ENV GATEWAY_UPSTREAM="http://go_gateway:8080" \
    NGINX_ENVSUBST_FILTER="^GATEWAY_"

COPY --from=builder /build/dist /usr/share/nginx/html
COPY frontend/nginx.conf /etc/nginx/templates/default.conf.template

USER 101

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=4s --start-period=10s --retries=5 \
    CMD ["wget", "-qO-", "http://127.0.0.1:8080/nginx-health"]
