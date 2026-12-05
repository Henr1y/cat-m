param(
    [string]$Address,
    [ValidateRange(1024,65535)]
    [int]$Port = 8444,
    [ValidateRange(1024,65535)]
    [int]$BackendPort = 7862,
    [string]$AllowedSubnet,
    [switch]$NoFirewall,
    [switch]$SkipStartup
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
if ($Port -eq $BackendPort) { throw 'The HTTPS gateway and loopback backend need different ports.' }
if ([string]::IsNullOrWhiteSpace($Address)) {
    $Address = Read-Host 'Enter the SERVER LAN IPv4 address'
}
if (-not $NoFirewall -and [string]::IsNullOrWhiteSpace($AllowedSubnet)) {
    $AllowedSubnet = Read-Host 'Enter an approved CLIENT IPv4/CIDR (one device uses /32)'
}
if (-not $NoFirewall -and $AllowedSubnet -notmatch '^[0-9.]+/([1-9]|[12][0-9]|3[0-2])$') {
    throw 'An explicit approved IPv4 CIDR is required. Use /32 for one client.'
}
$addressValue = [System.Net.IPAddress]::Parse($Address)
if ($addressValue.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) {
    throw 'The server address must be IPv4.'
}
$Address = $addressValue.ToString()
$state = Join-Path $env:LOCALAPPDATA 'CAT-M-Lab'
$pidFile = Join-Path $state 'supervisor.pid'
if (Test-Path -LiteralPath $pidFile -PathType Leaf) {
    $supervisorPid = 0
    if ([int]::TryParse((Get-Content -LiteralPath $pidFile -Raw).Trim(), [ref]$supervisorPid) -and
        (Get-Process -Id $supervisorPid -ErrorAction SilentlyContinue)) {
        throw 'A CAT-M instance is already running for this Windows user. Stop it before installing or changing ports.'
    }
}
$localIP = Get-NetIPAddress -AddressFamily IPv4 -IPAddress $Address -ErrorAction SilentlyContinue |
    Where-Object AddressState -eq Preferred | Select-Object -First 1
if (-not $localIP) {
    throw "IPv4 address $Address is not assigned to this computer. Check ipconfig and run the installer with -Address."
}
if (-not $NoFirewall) {
    $principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Run Install-Server.cmd as administrator to configure the Windows firewall.'
    }

}
foreach ($pair in @(@{ Port=$Port; Flag='-Port' }, @{ Port=$BackendPort; Flag='-BackendPort' })) {
    if (Get-NetTCPConnection -State Listen -LocalPort $pair.Port -ErrorAction SilentlyContinue) {
        throw "TCP $($pair.Port) is already in use. Choose an available port using $($pair.Flag)."
    }
}

$runtime = Join-Path $root 'runtime'
$python = Join-Path $runtime 'python.exe'
$marker = Join-Path $runtime 'cat-m-runtime-installed.txt'
$archive = Join-Path $root 'runtime-win64.tar.gz'
$checksum = Join-Path $root 'runtime-win64.sha256'
$expected = (Get-Content -LiteralPath $checksum -Raw).Trim()
if ($expected -notmatch '^[a-fA-F0-9]{64}$') { throw 'The runtime checksum file is invalid.' }
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
$env:Path = "$runtime;$runtime\Library\bin;$runtime\Scripts;$env:Path"
if (-not (Test-Path -LiteralPath $marker -PathType Leaf)) {
    if (Test-Path -LiteralPath $runtime) {
        throw 'An incomplete runtime directory exists. Extract the deployment ZIP to a fresh folder and retry.'
    }
    Write-Host 'Checking the bundled CAD runtime and extracting it. This may take a few minutes.'
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
        throw 'Runtime archive checksum mismatch. Copy the original ZIP again.'
    }
    New-Item -ItemType Directory -Path $runtime | Out-Null
    & "$env:SystemRoot\System32\tar.exe" -xf $archive -C $runtime
    if ($LASTEXITCODE -ne 0) { throw 'Runtime extraction failed. Check disk space and re-extract the deployment ZIP.' }
    & $python -I (Join-Path $PSScriptRoot 'relocate_lan_runtime.py')
    if ($LASTEXITCODE -ne 0) { throw 'Runtime relocation failed.' }
    Set-Content -LiteralPath $marker -Value $expected -Encoding ASCII
} elseif ((Get-Content -LiteralPath $marker -Raw).Trim() -ne $expected) {
    throw 'The installed runtime is from a different bundle. Extract this ZIP to a fresh folder.'
}

Push-Location -LiteralPath $root
try {
    & $python -E -s -c 'import tolrag; import OCC.Core.BRep, torch, dgl, occwl, timm, fastapi, uvicorn, vtkmodules.vtkRenderingCore; from tolrag.config import AAGNET_WEIGHTS; raise SystemExit(not AAGNET_WEIGHTS.is_file())'
    if ($LASTEXITCODE -ne 0) { throw 'The bundled computation dependencies could not be loaded.' }
    & (Join-Path $root 'scripts\install_lab_server.ps1') -Address $Address -Port $Port -BackendPort $BackendPort -Python $python -SkipStartup:$SkipStartup
    $ready = $false
    $deadline = [DateTime]::UtcNow.AddSeconds(40)
    do {
        $ca = Join-Path $state 'caddy-data\pki\authorities\local\root.crt'
        $ready = (Test-Path -LiteralPath $ca -PathType Leaf) -and
            [bool](Get-NetTCPConnection -State Listen -LocalAddress $Address -LocalPort $Port -ErrorAction SilentlyContinue) -and
            [bool](Get-NetTCPConnection -State Listen -LocalAddress '127.0.0.1' -LocalPort $BackendPort -ErrorAction SilentlyContinue)
        if (-not $ready) { Start-Sleep -Seconds 1 }
    } until ($ready -or [DateTime]::UtcNow -ge $deadline)
    if (-not $ready) { throw 'The gateway or backend did not start. Check the local CAT-M-Lab logs.' }
    & $python -E -s (Join-Path $root 'scripts\verify_lab_deployment.py')
    if ($LASTEXITCODE -ne 0) { throw 'Deployment verification failed. Check the local CAT-M-Lab logs.' }
    if (-not $NoFirewall) {
        & (Join-Path $root 'scripts\enable_lab_firewall.ps1') -Address $Address -Port $Port -AllowedSubnet $AllowedSubnet
        Write-Host "Firewall client scope: $AllowedSubnet"
    }
    & $python -E -s (Join-Path $root 'scripts\build_lab_client.py')
    if ($LASTEXITCODE -ne 0) { throw 'The server started, but client certificate export failed.' }
    Write-Host "CAT-M is ready on this computer: https://$($Address):$Port"
    Write-Host 'Use Show-Lab-Access.cmd locally for the generated login. Test from a second lab computer.'
} finally {
    Pop-Location
}
