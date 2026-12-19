#!/usr/bin/env bash
# Deploy Sirkulyr polyglot stack (FastAPI Backend, Go Gateway, React/Nginx Dashboard) to GCP Cloud Run.
# Required env vars: GCP_PROJECT_ID, GCP_REGION, CLOUD_SQL_PRIVATE_IP (zero hardcoded credentials).
set -euo pipefail

: "${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
: "${GCP_REGION:=asia-southeast2}"
: "${CLOUD_SQL_PRIVATE_IP:?Set CLOUD_SQL_PRIVATE_IP}"
: "${IMAGE_TAG:=$(git rev-parse --short HEAD 2>/dev/null || echo v1.0.0)}"

AR_REPO="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/sirkulyr"

echo "[1/4] Authenticating Docker to Artifact Registry ${AR_REPO}..."
gcloud auth configure-docker "${GCP_REGION}-docker.pkg.dev" --quiet

echo "[2/4] Building & pushing multi-stage non-root images..."
docker build -f backend/Dockerfile -t "${AR_REPO}/backend:${IMAGE_TAG}" .
docker build -f go_gateway/Dockerfile -t "${AR_REPO}/go-gateway:${IMAGE_TAG}" .
docker build -f frontend/Dockerfile -t "${AR_REPO}/frontend:${IMAGE_TAG}" .

docker push "${AR_REPO}/backend:${IMAGE_TAG}"
docker push "${AR_REPO}/go-gateway:${IMAGE_TAG}"
docker push "${AR_REPO}/frontend:${IMAGE_TAG}"

echo "[3/4] Deploying internal FastAPI Backend service..."
export GCP_PROJECT_ID GCP_REGION CLOUD_SQL_PRIVATE_IP IMAGE_TAG
envsubst < deploy/gcp/cloudrun-backend.yaml | gcloud run services replace - --project "${GCP_PROJECT_ID}" --region "${GCP_REGION}"
export BACKEND_CLOUD_RUN_URL
BACKEND_CLOUD_RUN_URL="$(gcloud run services describe sirkulyr-backend --project "${GCP_PROJECT_ID}" --region "${GCP_REGION}" --format='value(status.url)')"

echo "[4/4] Deploying Go High-Concurrency Gateway & React Operations Dashboard..."
export FRONTEND_CLOUD_RUN_URL="https://sirkulyr-frontend-${GCP_PROJECT_ID}.${GCP_REGION}.run.app"
envsubst < deploy/gcp/cloudrun-gateway.yaml | gcloud run services replace - --project "${GCP_PROJECT_ID}" --region "${GCP_REGION}"
export GATEWAY_CLOUD_RUN_URL
GATEWAY_CLOUD_RUN_URL="$(gcloud run services describe sirkulyr-go-gateway --project "${GCP_PROJECT_ID}" --region "${GCP_REGION}" --format='value(status.url)')"

envsubst < deploy/gcp/cloudrun-frontend.yaml | gcloud run services replace - --project "${GCP_PROJECT_ID}" --region "${GCP_REGION}"
echo "Deployment complete. Dashboard URL:"
gcloud run services describe sirkulyr-frontend --project "${GCP_PROJECT_ID}" --region "${GCP_REGION}" --format='value(status.url)'
