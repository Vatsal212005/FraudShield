[CmdletBinding()]
param([switch]$Demo, [switch]$Production, [int]$BackendPort = 8000, [int]$FrontendPort = 3000, [string]$Python)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
if (!$Python) {
    $current = @('data\repro-venv\Scripts\python.exe', '.venv\Scripts\python.exe') |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (!$current) { throw 'Install the pinned backend dependencies into an isolated environment first.' }
    $Python = (Resolve-Path -LiteralPath $current).Path
}
if (!(Test-Path 'frontend/node_modules/next')) { throw 'Install frontend dependencies with npm ci in frontend.' }
if (!(Test-Path 'artifacts/payment.json') -or !(Test-Path 'artifacts/crypto.json')) { throw 'The saved serving manifests are required.' }
if ($Production -and !(Test-Path 'frontend/.next/standalone/server.js')) {
    throw 'Run npm --prefix frontend run build before starting the production console.'
}
foreach ($port in @($BackendPort, $FrontendPort)) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $port)
    try { $listener.Start() } catch { throw "Port $port is already in use. Choose a different port." }
    finally { $listener.Stop() }
}
New-Item -ItemType Directory -Force 'data' | Out-Null
$env:FRAUDSHIELD_DATABASE_URL = 'sqlite:///data/console-local.db'
$env:FRAUDSHIELD_REDIS_URL = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NEXT_TELEMETRY_DISABLED = '1'
$env:NODE_OPTIONS = '--max-old-space-size=2048'
$env:BACKEND_URL = "http://127.0.0.1:$BackendPort"

function Start-ConsoleProcess($Executable, $ProcessArgs, $Directory, $Log) {
    $options = @{
        FilePath = $Executable; ArgumentList = $ProcessArgs; WorkingDirectory = $Directory
        WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = (Join-Path $root "data/$Log.out.log")
        RedirectStandardError = (Join-Path $root "data/$Log.err.log")
    }
    Start-Process @options
}
function Wait-ConsoleProcess($Process, $Url, $Attempts) {
    for ($try = 0; $try -lt $Attempts; $try++) {
        if ($Process.HasExited) { return $false }
        try { if ((Invoke-WebRequest -TimeoutSec 3 -Uri $Url -SkipHttpErrorCheck).StatusCode -eq 200) { return $true } }
        catch {}
        Start-Sleep -Milliseconds 650
    }
    return $false
}
& $Python -m alembic upgrade head
if ($LASTEXITCODE -ne 0) { throw 'Console database migration failed.' }
$apiArgs = @('-m','uvicorn','fraudshield.api:app','--host','127.0.0.1','--port',$BackendPort,'--no-access-log')
$backend = Start-ConsoleProcess $Python $apiArgs $root 'console-backend'
$web = $null
try {
    if (!(Wait-ConsoleProcess $backend "$env:BACKEND_URL/readyz" 15)) {
        throw 'Backend readiness timed out. See data/console-backend.err.log.'
    }
    $url = "http://127.0.0.1:$FrontendPort"
    if ($Demo) {
        $headers = @{}
        if ($env:FRAUDSHIELD_OPERATOR_KEY) { $headers['X-API-Key'] = $env:FRAUDSHIELD_OPERATOR_KEY }
        $streamList = Invoke-RestMethod -TimeoutSec 5 -Headers $headers "$env:BACKEND_URL/v1/console/streams"
        $existing = $streamList | Where-Object { $_.stream -like 'replay-*' } | Select-Object -First 1
        if (!$existing) {
            $request = @{
                TimeoutSec = 10; Headers = $headers; Uri = "$env:BACKEND_URL/v1/simulation/start"
                Method = 'Post'; ContentType = 'application/json'
                Body = '{"mode":"increased_fraud","seed":43,"count":540,"events_per_second":50}'
            }
            $existing = Invoke-RestMethod @request
        }
        $url += "?stream=$($existing.stream)"
    }
    if ($Production) {
        $env:HOSTNAME = '127.0.0.1'
        $env:PORT = [string]$FrontendPort
        Copy-Item -Path 'frontend/.next/static' -Destination 'frontend/.next/standalone/.next/' -Recurse -Force
        $web = Start-ConsoleProcess 'node.exe' @('server.js') (Join-Path $root 'frontend/.next/standalone') 'console-frontend'
    } else {
        $webArgs = @('node_modules/next/dist/bin/next','dev','--hostname','127.0.0.1','--port',$FrontendPort)
        $web = Start-ConsoleProcess 'node.exe' $webArgs (Join-Path $root 'frontend') 'console-frontend'
    }
    if (!(Wait-ConsoleProcess $web $url 28)) { throw 'Frontend readiness timed out. See data/console-frontend.err.log.' }
    Write-Output "FraudShield console: $url"
    Write-Output "Frontend PID $($web.Id), backend PID $($backend.Id). Logs are under data/."
} catch {
    if ($web -and !$web.HasExited) { & taskkill.exe /PID $web.Id /T /F | Out-Null }
    if (!$backend.HasExited) { & taskkill.exe /PID $backend.Id /T /F | Out-Null }
    throw
}
