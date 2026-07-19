# Batch transcribe: walk all .flac under an audio root (multi-folder), call
# moss_transcribe.py for each, write unified JSON mirroring the subfolder layout
# into OutRoot. Idempotent (skips existing non-empty output), serial (contract
# requires no concurrency), auto-starts the vLLM service and stops it when done.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\batch_transcribe.ps1
#   ... -AudioRoot "C:\...\AIConference2026\data" -OutRoot "C:\...\mossASR\results"
#   ... -NoStop        # keep service running after finishing
#   ... -Prompt "hotword1, hotword2"

param(
    [string]$AudioRoot = '',
    [string]$OutRoot   = '',
    [string]$Prompt    = '',
    [switch]$NoStop
)

$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot          # scripts 的父目录 = 仓库根
if (-not $OutRoot)   { $OutRoot   = Join-Path $repo 'results' }
# AIConference2026 默认与本仓库并列；显式传 -AudioRoot 可覆盖。
if (-not $AudioRoot) { $AudioRoot = Join-Path (Split-Path -Parent $repo) 'AIConference2026\data' }
$py   = Join-Path $repo 'MOSS-Transcribe-Diarize\.venv\Scripts\python.exe'
$cli  = Join-Path $repo 'scripts\moss_transcribe.py'
$startPs1 = Join-Path $repo 'scripts\start_server.ps1'
$stopPs1  = Join-Path $repo 'scripts\stop_server.ps1'

if (-not (Test-Path -LiteralPath $py))  { Write-Host "FATAL: venv python not found: $py"; exit 2 }
if (-not (Test-Path -LiteralPath $cli)) { Write-Host "FATAL: CLI not found: $cli"; exit 2 }
if (-not (Test-Path -LiteralPath $AudioRoot)) { Write-Host "FATAL: AudioRoot not found: $AudioRoot"; exit 2 }

function Get-VideoId([string]$name) {
    $m = [regex]::Matches($name, '\[([A-Za-z0-9_-]{6,})\]')
    if ($m.Count -gt 0) { return $m[$m.Count - 1].Groups[1].Value }
    return $null
}

# 1) Ensure service is up (idempotent; blocks until healthy or fails)
Write-Host "[batch] starting vLLM service (idempotent)..."
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $startPs1
if ($LASTEXITCODE -ne 0) { Write-Host "FATAL: service failed to start"; exit 1 }

# 2) Collect audio (multi-folder), transcribe each mirroring the subfolder layout
$flacs = Get-ChildItem -Path $AudioRoot -Recurse -Filter *.flac | Sort-Object FullName
$total = $flacs.Count
$done = 0; $skip = 0; $fail = 0; $i = 0
$failed = @()
$rootFull = (Resolve-Path -LiteralPath $AudioRoot).Path.TrimEnd('\')

Write-Host "[batch] $total audio files -> $OutRoot (mirrored subfolders)"
$t0 = Get-Date

foreach ($f in $flacs) {
    $i++
    $vid = Get-VideoId $f.BaseName
    $name = if ($vid) { $vid } else { $f.BaseName }

    # relative subfolder of this audio under AudioRoot -> mirror under OutRoot
    $rel = $f.DirectoryName.Substring($rootFull.Length).TrimStart('\')
    $outDir = if ($rel) { Join-Path $OutRoot $rel } else { $OutRoot }
    $out = Join-Path $outDir "$name.json"

    if ((Test-Path -LiteralPath $out) -and ((Get-Item -LiteralPath $out).Length -gt 0)) {
        $skip++
        Write-Host ("[{0}/{1}] SKIP {2}" -f $i, $total, $name)
        continue
    }
    if (-not (Test-Path -LiteralPath $outDir)) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }

    $cliArgs = @($cli, $f.FullName, '--out', $out)
    if ($vid)    { $cliArgs += @('--video-id', $vid) }
    if ($Prompt) { $cliArgs += @('--prompt', $Prompt) }

    $ts0 = Get-Date
    & $py @cliArgs
    $rc = $LASTEXITCODE
    $secs = [int]((Get-Date) - $ts0).TotalSeconds

    if ($rc -eq 0 -and (Test-Path -LiteralPath $out) -and ((Get-Item -LiteralPath $out).Length -gt 0)) {
        $done++
        Write-Host ("[{0}/{1}] OK   {2}  ({3}s)" -f $i, $total, $name, $secs)
    } else {
        $fail++
        $failed += $f.FullName
        Write-Host ("[{0}/{1}] FAIL {2}  (exit {3})" -f $i, $total, $name, $rc)
    }
}

$dt = [int]((Get-Date) - $t0).TotalSeconds
Write-Host ("[batch] DONE ok=$done skip=$skip fail=$fail total=$total in ${dt}s")
if ($failed.Count -gt 0) {
    Write-Host "[batch] FAILED FILES:"
    $failed | ForEach-Object { Write-Host "  $_" }
}

# 3) Stop service unless -NoStop
if (-not $NoStop) {
    Write-Host "[batch] stopping vLLM service..."
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $stopPs1
}

if ($fail -gt 0) { exit 1 } else { exit 0 }
