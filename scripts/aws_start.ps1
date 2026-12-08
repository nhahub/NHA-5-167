<#
.SYNOPSIS
    Starts (or recreates) ALB, Target Group, and ECS Fargate Service from the existing ECR image
    and updates the CloudFront distribution origin so the same HTTPS URL works immediately.
#>
param(
    [string]$Region = "us-east-1",
    [string]$ClusterName = "traffic-vision-cluster",
    [string]$ServiceName = "traffic-vision-service",
    [string]$TaskFamily = "traffic-vision-task",
    [string]$AlbName = "traffic-vision-alb",
    [string]$TargetGroupName = "traffic-vision-tg",
    [string]$CloudFrontId = "E2PSWTER91QHPS"
)

$ErrorActionPreference = "Stop"

Write-Host "1/5 Resolving default VPC, subnets, and security groups..." -ForegroundColor Cyan
$vpcId = aws ec2 describe-vpcs --filters "Name=isDefault,Values=true" --query "Vpcs[0].VpcId" --output text --region $Region
$subnets = (aws ec2 describe-subnets --filters "Name=vpc-id,Values=$vpcId" --query "Subnets[?MapPublicIpOnLaunch].SubnetId" --output text --region $Region).Split("`t") | Select-Object -First 2
$albSg = aws ec2 describe-security-groups --filters "Name=vpc-id,Values=$vpcId" "Name=group-name,Values=traffic-vision-alb-sg" --query "SecurityGroups[0].GroupId" --output text --region $Region
$ecsSg = aws ec2 describe-security-groups --filters "Name=vpc-id,Values=$vpcId" "Name=group-name,Values=traffic-vision-ecs-sg" --query "SecurityGroups[0].GroupId" --output text --region $Region

Write-Host "2/5 Ensuring Target Group ($TargetGroupName) with Sticky Sessions..." -ForegroundColor Cyan
$tgArn = $null
try {
    $tgArn = aws elbv2 describe-target-groups --names $TargetGroupName --query "TargetGroups[0].TargetGroupArn" --output text --region $Region 2>$null
} catch {}
if (-not $tgArn -or -not $tgArn.StartsWith("arn:")) {
    $tgArn = aws elbv2 create-target-group --name $TargetGroupName --protocol HTTP --port 8501 --vpc-id $vpcId --target-type ip --health-check-protocol HTTP --health-check-path "/_stcore/health" --health-check-interval-seconds 30 --health-check-timeout-seconds 5 --healthy-threshold-count 2 --unhealthy-threshold-count 3 --region $Region --query "TargetGroups[0].TargetGroupArn" --output text
    aws elbv2 modify-target-group-attributes --target-group-arn $tgArn --attributes Key=stickiness.enabled,Value=true Key=stickiness.type,Value=lb_cookie Key=stickiness.lb_cookie.duration_seconds,Value=86400 --region $Region | Out-Null
}

Write-Host "3/5 Ensuring Application Load Balancer ($AlbName)..." -ForegroundColor Cyan
$albArn = $null
$albDns = $null
try {
    $albInfo = aws elbv2 describe-load-balancers --names $AlbName --query "LoadBalancers[0].[LoadBalancerArn,DNSName]" --output text --region $Region 2>$null
    if ($albInfo -and $albInfo.StartsWith("arn:")) {
        $parts = $albInfo.Split("`t")
        $albArn = $parts[0]
        $albDns = $parts[1]
    }
} catch {}
if (-not $albArn) {
    $albInfo = aws elbv2 create-load-balancer --name $AlbName --subnets $subnets[0] $subnets[1] --security-groups $albSg --scheme internet-facing --type application --ip-address-type ipv4 --region $Region --query "LoadBalancers[0].[LoadBalancerArn,DNSName]" --output text
    $parts = $albInfo.Split("`t")
    $albArn = $parts[0]
    $albDns = $parts[1]
    aws elbv2 create-listener --load-balancer-arn $albArn --protocol HTTP --port 80 --default-actions "Type=forward,TargetGroupArn=$tgArn" --region $Region | Out-Null
}

Write-Host "4/5 Syncing CloudFront ($CloudFrontId) origin to $albDns..." -ForegroundColor Cyan
$cfJsonPath = Join-Path $env:TEMP "cf_dist_update.json"
$cfOut = aws cloudfront get-distribution-config --id $CloudFrontId --output json | ConvertFrom-Json
$etag = $cfOut.ETag
if ($cfOut.DistributionConfig.Origins.Items[0].DomainName -ne $albDns) {
    $cfOut.DistributionConfig.Origins.Items[0].DomainName = $albDns
    $cfOut.DistributionConfig | ConvertTo-Json -Depth 20 | Set-Content -Path $cfJsonPath -Encoding utf8
    aws cloudfront update-distribution --id $CloudFrontId --if-match $etag --distribution-config "file://$cfJsonPath" | Out-Null
}
$cfDomain = aws cloudfront get-distribution --id $CloudFrontId --query "Distribution.DomainName" --output text

Write-Host "5/5 Starting ECS Service ($ServiceName)..." -ForegroundColor Cyan
$svcStatus = aws ecs describe-services --cluster $ClusterName --services $ServiceName --query "services[0].status" --output text --region $Region 2>$null
if ($svcStatus -eq "ACTIVE") {
    aws ecs update-service --cluster $ClusterName --service $ServiceName --desired-count 1 --region $Region | Out-Null
} else {
    $subList = $subnets -join ","
    aws ecs create-service --cluster $ClusterName --service-name $ServiceName --task-definition $TaskFamily --desired-count 1 --launch-type FARGATE --network-configuration "awsvpcConfiguration={subnets=[$subList],securityGroups=[$ecsSg],assignPublicIp=ENABLED}" --load-balancers "targetGroupArn=$tgArn,containerName=traffic-vision-app,containerPort=8501" --health-check-grace-period-seconds 60 --region $Region | Out-Null
}

Write-Host "`nWaiting for target health (~2 minutes)..." -ForegroundColor Yellow
for ($i = 0; $i -lt 24; $i++) {
    $state = aws elbv2 describe-target-health --target-group-arn $tgArn --region $Region --query "TargetHealthDescriptions[0].TargetHealth.State" --output text 2>$null
    Write-Host "[$($i+1)/24] TargetHealth=$state"
    if ($state -eq "healthy") { break }
    Start-Sleep -Seconds 15
}

Write-Host "`nLIVE HTTPS URL: https://$cfDomain" -ForegroundColor Green
