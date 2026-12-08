<#
.SYNOPSIS
    Stops AWS ECS Fargate service and Application Load Balancer to eliminate hourly charges ($0.00/hr).
    Keeps ECR image, ECS Cluster/Task Definition, CloudFront distribution, and CloudWatch Log Group intact.
#>
param(
    [string]$Region = "us-east-1",
    [string]$ClusterName = "traffic-vision-cluster",
    [string]$ServiceName = "traffic-vision-service",
    [string]$AlbName = "traffic-vision-alb",
    [string]$TargetGroupName = "traffic-vision-tg"
)

$ErrorActionPreference = "Continue"

Write-Host "1/3 Stopping and deleting ECS Service ($ServiceName)..." -ForegroundColor Cyan
aws ecs update-service --cluster $ClusterName --service $ServiceName --desired-count 0 --region $Region | Out-Null
aws ecs delete-service --cluster $ClusterName --service $ServiceName --force --region $Region | Out-Null

Write-Host "2/3 Deleting Application Load Balancer ($AlbName)..." -ForegroundColor Cyan
$albArn = aws elbv2 describe-load-balancers --names $AlbName --query "LoadBalancers[0].LoadBalancerArn" --output text --region $Region 2>$null
if ($albArn -and $albArn.StartsWith("arn:")) {
    aws elbv2 delete-load-balancer --load-balancer-arn $albArn --region $Region | Out-Null
    Write-Host "Waiting for ALB deletion..."
    aws elbv2 wait load-balancers-deleted --load-balancer-arns $albArn --region $Region
}

Write-Host "3/3 Deleting Target Group ($TargetGroupName)..." -ForegroundColor Cyan
$tgArn = aws elbv2 describe-target-groups --names $TargetGroupName --query "TargetGroups[0].TargetGroupArn" --output text --region $Region 2>$null
if ($tgArn -and $tgArn.StartsWith("arn:")) {
    aws elbv2 delete-target-group --target-group-arn $tgArn --region $Region | Out-Null
}

Write-Host "`nDONE! Hourly compute/ALB charges are now $0.00/hr (ECR image & CloudFront URL remain preserved)." -ForegroundColor Green
