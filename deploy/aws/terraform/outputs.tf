output "alb_https_dns_name" {
  description = "HTTPS endpoint DNS name of the Sirkulyr Application Load Balancer"
  value       = aws_lb.main.dns_name
}

output "ecr_repository_urls" {
  description = "Immutable KMS-encrypted Amazon ECR repository URLs"
  value       = { for k, r in aws_ecr_repository.services : k => r.repository_url }
}

output "ecs_cluster_name" {
  description = "Name of the Sirkulyr AWS ECS Fargate cluster"
  value       = aws_ecs_cluster.main.name
}
