$stateDirectory = Join-Path $env:LOCALAPPDATA 'CAT-M-Lab'
New-Item -ItemType File -Force -Path (Join-Path $stateDirectory 'stop.request') | Out-Null
Write-Host 'Stop requested. The gateway closes within approximately five seconds.'
