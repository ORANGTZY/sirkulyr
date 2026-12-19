variable "aws_region" {
  description = "Target AWS region (e.g., ap-southeast-3 Jakarta)"
  type        = string
  default     = "ap-southeast-3"
}

variable "environment" {
  description = "Deployment environment label"
  type        = string
  default     = "prod"
}

variable "vpc_id" {
  description = "Existing VPC ID hosting public ALB subnets and private Fargate/RDS subnets"
  type        = string
}

variable "public_subnet_ids" {
  description = "Public subnet IDs for the HTTPS Application Load Balancer"
  type        = list(string)
}

variable "private_subnet_ids" {
  description = "Private subnet IDs for ECS Fargate tasks (no public IP)"
  type        = list(string)
}

variable "acm_certificate_arn" {
  description = "ACM TLS certificate ARN for the HTTPS listener on port 443"
  type        = string
}

variable "allowed_ingress_cidrs" {
  description = "Explicit CIDR ranges permitted to access the NOC Operations Dashboard / Gateway"
  type        = list(string)
}

variable "image_tag" {
  description = "Immutable container image tag deployed to ECR"
  type        = string
  default     = "v1.0.0"
}
