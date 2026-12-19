#!/usr/bin/env bash
# Build, push to Amazon ECR, and roll out Sirkulyr on AWS ECS Fargate.
# Required env vars: AWS_ACCOUNT_ID, AWS_REGION (zero hardcoded credentials).
set -euo pipefail

: "${AWS_ACCOUNT_ID:?Set AWS_ACCOUNT_ID}"
: "${AWS_REGION:=ap-southeast-3}"
: "${ECS_CLUSTER:=sirkulyr-prod-cluster}"
: "${ECS_SERVICE:=sirkulyr-prod-service}"
: "${IMAGE_TAG:=$(git rev-parse --short HEAD 2>/dev/null || echo v1.0.0)}"

ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

echo "[1/3] Logging into Amazon ECR (${ECR_REGISTRY})..."
aws ecr get-login-password --region "${AWS_REGION}" | docker login --username AWS --password-stdin "${ECR_REGISTRY}"

echo "[2/3] Building & pushing multi-stage non-root images..."
docker build -f backend/Dockerfile -t "${ECR_REGISTRY}/sirkulyr-backend:${IMAGE_TAG}" .
docker build -f go_gateway/Dockerfile -t "${ECR_REGISTRY}/sirkulyr-go-gateway:${IMAGE_TAG}" .
docker build -f frontend/Dockerfile -t "${ECR_REGISTRY}/sirkulyr-frontend:${IMAGE_TAG}" .

docker push "${ECR_REGISTRY}/sirkulyr-backend:${IMAGE_TAG}"
docker push "${ECR_REGISTRY}/sirkulyr-go-gateway:${IMAGE_TAG}"
docker push "${ECR_REGISTRY}/sirkulyr-frontend:${IMAGE_TAG}"

echo "[3/3] Triggering zero-downtime AWS ECS Fargate rolling deployment..."
aws ecs update-service \
  --region "${AWS_REGION}" \
  --cluster "${ECS_CLUSTER}" \
  --service "${ECS_SERVICE}" \
  --force-new-deployment \
  --query "service.deployments[0].{status:status,desiredCount:desiredCount}"
