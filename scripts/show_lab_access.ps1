# Run locally in PowerShell. Never paste the resulting password into chat or logs.
$ErrorActionPreference = 'Stop'
$stateDirectory = Join-Path $env:LOCALAPPDATA 'CAT-M-Lab'
$settings = Get-Content -LiteralPath (Join-Path $stateDirectory 'settings.json') -Raw | ConvertFrom-Json
$credential = Import-Clixml -LiteralPath (Join-Path $stateDirectory 'access.clixml')
Write-Host "URL: https://$($settings.address):$($settings.port)"
Write-Host "Username: $($credential.UserName)"
Write-Host "Password: $($credential.GetNetworkCredential().Password)"
Write-Host 'Share only with authorized laboratory members. Run history is shared.'
