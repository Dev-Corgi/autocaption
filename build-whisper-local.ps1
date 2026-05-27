# Whisper 로컬 이미지 재빌드 전, 같은 이름의 이전 이미지를 지워 디스크 공간을 확보합니다.
# 사용: .\build-whisper-local.ps1
# (관리자/실행 정책: 필요 시 Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)

$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$image = "whisper-local"
$legacy = "whisperx-local"

Write-Host "Stopping containers using image $image (if any)..." -ForegroundColor Cyan
docker ps -aq --filter "ancestor=$image" | ForEach-Object { docker rm -f $_ 2>$null }
docker ps -aq --filter "ancestor=$legacy" | ForEach-Object { docker rm -f $_ 2>$null }

Write-Host "Removing images: $image, $legacy ..." -ForegroundColor Cyan
docker rmi -f $image 2>$null
docker rmi -f $legacy 2>$null

Write-Host "Pruning dangling images (untagged layers)..." -ForegroundColor Cyan
docker image prune -f

Write-Host "Building $image ..." -ForegroundColor Green
docker build -t $image $here
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done: docker images | Select-String whisper" -ForegroundColor Green
docker images $image

$cacheVol = "whisper-autocaption-cache"
Write-Host "Ensuring Docker cache volume: $cacheVol ..." -ForegroundColor Cyan
docker volume create $cacheVol 2>$null | Out-Null
Write-Host "Cache volume ready (HF/torch hub → faster reruns)." -ForegroundColor Green
