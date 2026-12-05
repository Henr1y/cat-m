param(
    [string]$Address = '127.0.0.1',
    [ValidateRange(1,65535)]
    [int]$Port = 8444,
    [Parameter(Mandatory=$true)][string]$Python,
    [ValidateRange(1,65535)]
    [int]$BackendPort = 7862,
    [switch]$SkipStartup
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$stateDirectory = Join-Path $env:LOCALAPPDATA 'CAT-M-Lab'
$caddyExecutable = Join-Path $projectRoot 'external\caddy\caddy.exe'
if (-not (Test-Path -LiteralPath $caddyExecutable)) { throw 'Verified Caddy binary is required.' }
if (-not (Test-Path -LiteralPath $Python)) { throw 'CAD Python runtime not found.' }
$Python = (Resolve-Path -LiteralPath $Python).Path
$pythonWindowless = Join-Path (Split-Path $Python -Parent) 'pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonWindowless -PathType Leaf)) { throw 'pythonw.exe is missing from the CAD runtime.' }
if ($Port -eq $BackendPort) { throw 'The HTTPS gateway and loopback backend need different ports.' }
$parsedAddress = [System.Net.IPAddress]::Parse($Address)
if ($parsedAddress.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) { throw 'An IPv4 address is required.' }
$Address = $parsedAddress.ToString()
$bindAddresses = (@($Address, '127.0.0.1') | Select-Object -Unique) -join ' '
New-Item -ItemType Directory -Force -Path $stateDirectory | Out-Null
$userSid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
& icacls.exe $stateDirectory /inheritance:r /grant:r "*${userSid}:(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Could not protect deployment configuration.' }
$credentialPath = Join-Path $stateDirectory 'access.clixml'
if (-not (Test-Path -LiteralPath $credentialPath)) {
    $randomBytes = New-Object byte[] 24
    $randomSource = [Security.Cryptography.RandomNumberGenerator]::Create()
    $randomSource.GetBytes($randomBytes)
    $randomSource.Dispose()
    $password = [Convert]::ToBase64String($randomBytes).TrimEnd('=').Replace('+','-').Replace('/','_')
    $credential = New-Object Management.Automation.PSCredential('lab', (ConvertTo-SecureString $password -AsPlainText -Force))
    $credential | Export-Clixml -LiteralPath $credentialPath
} else {
    $credential = Import-Clixml -LiteralPath $credentialPath
    $password = $credential.GetNetworkCredential().Password
}
$hashStartInfo = New-Object Diagnostics.ProcessStartInfo
$hashStartInfo.FileName = $caddyExecutable
$hashStartInfo.Arguments = 'hash-password'
$hashStartInfo.UseShellExecute = $false
$hashStartInfo.CreateNoWindow = $true
$hashStartInfo.RedirectStandardInput = $true
$hashStartInfo.RedirectStandardOutput = $true
$hashStartInfo.RedirectStandardError = $true
$hashProcess = [Diagnostics.Process]::Start($hashStartInfo)
# Write the exact password without PowerShell pipeline CRLF conversion.
$hashProcess.StandardInput.Write($password + "`n")
$hashProcess.StandardInput.Close()
$passwordHash = $hashProcess.StandardOutput.ReadToEnd().Trim()
$null = $hashProcess.StandardError.ReadToEnd()
$hashProcess.WaitForExit()
if ($hashProcess.ExitCode -ne 0 -or -not $passwordHash.StartsWith('$2')) { throw 'Password hashing failed.' }
$password = $null
$storagePath = (Join-Path $stateDirectory 'caddy-data').Replace('\','/')
$template = @'
{
    admin off
    auto_https disable_redirects
    skip_install_trust
    persist_config off
    storage file_system {
        root "__STORAGE__"
    }
}
https://__ADDRESS__:__PORT__, https://localhost:__PORT__ {
    bind __BIND__
    tls internal
    basic_auth {
        lab __HASH__
    }
    request_body {
        max_size 760MB
    }
    header {
        X-Content-Type-Options nosniff
        Referrer-Policy same-origin
        -Server
    }
    reverse_proxy 127.0.0.1:__BACKEND__
}
'@
$template.Replace('__STORAGE__',$storagePath).Replace('__ADDRESS__',$Address).Replace('__PORT__',[string]$Port).Replace('__HASH__',$passwordHash).Replace('__BIND__',$bindAddresses).Replace('__BACKEND__',[string]$BackendPort) |
    Set-Content -LiteralPath (Join-Path $stateDirectory 'Caddyfile') -Encoding ASCII
@{ address=$Address; port=$Port; backend_port=$BackendPort; python=$Python; project=$projectRoot } | ConvertTo-Json |
    Set-Content -LiteralPath (Join-Path $stateDirectory 'settings.json') -Encoding UTF8
& $caddyExecutable validate --config (Join-Path $stateDirectory 'Caddyfile')
if ($LASTEXITCODE -ne 0) { throw 'Invalid gateway configuration.' }
$supervisorArguments = '"' + (Join-Path $PSScriptRoot 'lab_server.py') + '"'
if (-not $SkipStartup) {
    $startupDirectory = [Environment]::GetFolderPath('Startup')
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut((Join-Path $startupDirectory 'CAT-M Lab Server.lnk'))
    $shortcut.TargetPath = $pythonWindowless
    $shortcut.Arguments = $supervisorArguments
    $shortcut.WorkingDirectory = $projectRoot
    $shortcut.WindowStyle = 7
    $shortcut.Description = 'Authenticated CAT-M laboratory server'
    $shortcut.Save()
}
$stopPath = Join-Path $stateDirectory 'stop.request'
if (Test-Path -LiteralPath $stopPath) { Remove-Item -LiteralPath $stopPath }
$pythonRoot = Split-Path $Python -Parent
$previousPath = $env:Path
try {
    $env:Path = "$pythonRoot;$pythonRoot\Library\bin;$pythonRoot\Scripts;$previousPath"
    Start-Process -FilePath $pythonWindowless -ArgumentList $supervisorArguments -WorkingDirectory $projectRoot -WindowStyle Hidden
} finally {
    $env:Path = $previousPath
}
Write-Output "Lab gateway is starting at https://${Address}:${Port}."
if (-not $SkipStartup) { Write-Output 'Startup occurs when this Windows user signs in.' }
