param(
    [int]$Port = 8517,
    [string]$OutputDir = "output/dart_image_simulator_examples/gui_validation",
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    throw "Port $Port is already in use."
}

$packageRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$app = Join-Path $packageRoot "app.py"
$browserScript = Join-Path $packageRoot "tools\gui_smoke.cjs"
$process = $null

try {
    $arguments = @(
        "-m", "streamlit", "run", $app,
        "--server.port", "$Port",
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false"
    )
    $process = Start-Process `
        -FilePath $Python `
        -ArgumentList $arguments `
        -WorkingDirectory $packageRoot `
        -WindowStyle Hidden `
        -PassThru

    $healthy = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        Start-Sleep -Milliseconds 500
        try {
            $response = Invoke-WebRequest `
                -Uri "http://127.0.0.1:$Port/_stcore/health" `
                -UseBasicParsing `
                -TimeoutSec 2
            if ($response.StatusCode -eq 200) {
                $healthy = $true
                break
            }
        } catch {
            if ($process.HasExited) {
                throw "Streamlit exited before health check: $($process.ExitCode)"
            }
        }
    }
    if (-not $healthy) {
        throw "Streamlit did not pass health check within 30 seconds."
    }

    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
    if (-not $env:NODE_PATH) {
        $repoRoot = Split-Path -Parent $packageRoot
        $cacheRoot = Join-Path $repoRoot "tmp\npm-cache\_npx"
        $nodeModules = Get-ChildItem `
            -Path $cacheRoot `
            -Recurse `
            -Directory `
            -Filter "node_modules" `
            -ErrorAction SilentlyContinue |
            Where-Object { Test-Path (Join-Path $_.FullName "playwright-core") } |
            Select-Object -First 1
        if ($nodeModules) {
            $env:NODE_PATH = $nodeModules.FullName
        }
    }
    & node $browserScript "$Port" $OutputDir
    if ($LASTEXITCODE -ne 0) {
        throw "Browser smoke test failed: $LASTEXITCODE"
    }
} finally {
    if ($process -and -not $process.HasExited) {
        Stop-Process -Id $process.Id -Force
        $process.WaitForExit()
    }
}
