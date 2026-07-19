# 停止 WSL2 里的 vLLM 服务并释放显存
wsl.exe -d Ubuntu-24.04 --user root -- bash -c 'pkill -f "vllm serv[e]"; pkill -f "EngineCor[e]"; sleep 2; echo stopped'
Write-Host "[OK] 服务已停止。如需彻底释放 WSL 内存可再执行: wsl --shutdown"
