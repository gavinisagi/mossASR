# 启动 WSL2 里的 MOSS-Transcribe-Diarize vLLM 服务(幂等:已在运行则直接返回)
$ErrorActionPreference = 'Stop'

function Test-Health {
    try {
        $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2 -UseBasicParsing
        return $r.StatusCode -eq 200
    } catch { return $false }
}

if (Test-Health) {
    Write-Host "[OK] 服务已在运行: http://127.0.0.1:8000"
    exit 0
}

Write-Host "[..] 启动 vLLM 服务(WSL2 Ubuntu-24.04),首次启动约需 2-3 分钟..."
Start-Process -FilePath 'wsl.exe' `
    -ArgumentList '-d','Ubuntu-24.04','--user','root','--','bash','-c','/opt/moss/serve.sh >> /opt/moss/vllm.log 2>&1' `
    -WindowStyle Hidden

$deadline = (Get-Date).AddMinutes(6)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 5
    if (Test-Health) {
        Write-Host "[OK] 服务就绪: http://127.0.0.1:8000/v1/audio/transcriptions"
        exit 0
    }
}

Write-Host "[错误] 服务 6 分钟内未就绪。查看日志:"
Write-Host "  wsl -d Ubuntu-24.04 --user root -- tail -50 /opt/moss/vllm.log"
exit 1
