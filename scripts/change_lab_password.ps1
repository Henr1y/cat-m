param(
    [Security.SecureString]$NewPassword,
    [Security.SecureString]$ConfirmPassword,
    [switch]$SkipGatewayRestart,
    [string]$StateDirectory = (Join-Path $env:LOCALAPPDATA 'CAT-M-Lab')
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$caddyExecutable = Join-Path $projectRoot 'external\caddy\caddy.exe'
$configPath = Join-Path $stateDirectory 'Caddyfile'
$credentialPath = Join-Path $stateDirectory 'access.clixml'
$pendingConfig = Join-Path $stateDirectory 'Caddyfile.pending'
$pendingCredential = Join-Path $stateDirectory 'access.pending.clixml'
if (-not (Test-Path -LiteralPath $configPath) -or -not (Test-Path -LiteralPath $credentialPath)) {
    throw 'Run this script under the Windows account that installed the lab server.'
}
if (-not $NewPassword) { $NewPassword = Read-Host 'New lab password (at least 12 characters)' -AsSecureString }
if (-not $ConfirmPassword) { $ConfirmPassword = Read-Host 'Confirm new lab password' -AsSecureString }
$newCredential = New-Object Management.Automation.PSCredential('lab', $NewPassword)
$confirmation = New-Object Management.Automation.PSCredential('lab', $ConfirmPassword)
$passwordText = $newCredential.GetNetworkCredential().Password
if (-not [string]::Equals($passwordText, $confirmation.GetNetworkCredential().Password, [StringComparison]::Ordinal)) {
    throw 'Passwords do not match. The current password was not changed.'
}
# bcrypt limits input to 72 bytes. Reject line breaks consumed by the stdin reader.
$passwordBytes = [Text.Encoding]::UTF8.GetByteCount($passwordText)
if ($passwordText.Length -lt 12 -or $passwordBytes -gt 72 -or $passwordText.Contains("`r") -or $passwordText.Contains("`n")) {
    throw 'Use at least 12 characters, at most 72 UTF-8 bytes, and no line breaks. The current password was not changed.'
}
$settings = Get-Content -LiteralPath (Join-Path $stateDirectory 'settings.json') -Raw | ConvertFrom-Json
$gatewayIds = @()
if (-not $SkipGatewayRestart) {
    $gatewayIds = @(Get-NetTCPConnection -State Listen -LocalPort $settings.port -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    foreach ($gatewayId in $gatewayIds) {
        if ((Get-Process -Id $gatewayId).Path -ne $caddyExecutable) {
            throw 'Unexpected process on the gateway port. The current password was not changed.'
        }
        $supervisorId = [int](Get-Content -LiteralPath (Join-Path $stateDirectory 'supervisor.pid'))
        $gatewayInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$gatewayId"
        if ($gatewayInfo.ParentProcessId -ne $supervisorId) {
            throw 'Gateway is not supervised. The current password was not changed.'
        }
    }
}
$originalConfig = [IO.File]::ReadAllText($configPath)
$originalCredential = [IO.File]::ReadAllText($credentialPath)
$pattern = '(?m)^(\s*lab\s+)\S+\s*$'
if ([regex]::Matches($originalConfig, $pattern).Count -ne 1) {
    throw 'Expected exactly one lab authentication entry. The current password was not changed.'
}
$changed = $false
$phase = 'hashing'
try {
    $startInfo = New-Object Diagnostics.ProcessStartInfo
    $startInfo.FileName = $caddyExecutable
    $startInfo.Arguments = 'hash-password'
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardInput = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $hashProcess = [Diagnostics.Process]::Start($startInfo)
    $hashProcess.StandardInput.Write($passwordText + "`n")
    $hashProcess.StandardInput.Close()
    $passwordHash = $hashProcess.StandardOutput.ReadToEnd().Trim()
    $null = $hashProcess.StandardError.ReadToEnd()
    $hashProcess.WaitForExit()
    if ($hashProcess.ExitCode -ne 0 -or -not $passwordHash.StartsWith('$2')) { throw 'Hashing failed.' }
    $updatedConfig = [regex]::Replace($originalConfig, $pattern, [Text.RegularExpressions.MatchEvaluator]{
        param($match)
        return $match.Groups[1].Value + $passwordHash
    })
    $phase = 'configuration validation'
    [IO.File]::WriteAllText($pendingConfig, $updatedConfig, [Text.Encoding]::ASCII)
    $validateInfo = New-Object Diagnostics.ProcessStartInfo
    $validateInfo.FileName = $caddyExecutable
    $validateInfo.Arguments = 'validate --config "' + $pendingConfig + '" --adapter caddyfile'
    $validateInfo.UseShellExecute = $false
    $validateInfo.CreateNoWindow = $true
    $validateInfo.RedirectStandardOutput = $true
    $validateInfo.RedirectStandardError = $true
    $validateProcess = [Diagnostics.Process]::Start($validateInfo)
    $null = $validateProcess.StandardOutput.ReadToEnd()
    $null = $validateProcess.StandardError.ReadToEnd()
    $validateProcess.WaitForExit()
    if ($validateProcess.ExitCode -ne 0) { throw 'Gateway configuration validation failed.' }
    $phase = 'credential storage'
    $newCredential | Export-Clixml -LiteralPath $pendingCredential
    [IO.File]::Replace($pendingCredential, $credentialPath, [Management.Automation.Language.NullString]::Value)
    $changed = $true
    [IO.File]::Replace($pendingConfig, $configPath, [Management.Automation.Language.NullString]::Value)
} catch {
    if ($changed) {
        [IO.File]::WriteAllText($credentialPath, $originalCredential)
        [IO.File]::WriteAllText($configPath, $originalConfig)
    }
    throw "Password update failed during $phase. The previous configuration was retained."
} finally {
    $passwordText = $null
    foreach ($temporaryPath in @($pendingConfig, $pendingCredential)) {
        if (Test-Path -LiteralPath $temporaryPath) { Remove-Item -LiteralPath $temporaryPath }
    }
}
if (-not $SkipGatewayRestart) {
    foreach ($gatewayId in $gatewayIds) { Stop-Process -Id $gatewayId }
    if ($gatewayIds.Count -gt 0) {
        $recovered = $false
        for ($attempt = 0; $attempt -lt 15; $attempt++) {
            Start-Sleep -Seconds 1
            $newGateway = @(Get-NetTCPConnection -State Listen -LocalPort $settings.port -ErrorAction SilentlyContinue |
                Select-Object -ExpandProperty OwningProcess -Unique)
            if ($newGateway.Count -gt 0 -and @($newGateway | Where-Object { $gatewayIds -contains $_ }).Count -eq 0) {
                $recovered = $true
                break
            }
        }
        if (-not $recovered) { throw 'Password saved, but the gateway did not recover. Run install_lab_server.ps1 to start it.' }
        Write-Host 'Password updated and the HTTPS gateway restarted. Computation backend was not restarted.'
    } else {
        Write-Host 'Password saved. The new password takes effect when the lab gateway starts.'
    }
} else {
    Write-Host 'Password saved. Restart the gateway to activate the new password.'
}
Write-Host 'Username remains lab. Share the new password only with authorized members.'
