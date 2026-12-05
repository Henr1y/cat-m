param(
    [Parameter(Mandatory=$true)][string]$Address,
    [Parameter(Mandatory=$true)][string]$AllowedSubnet,
    [int]$Port = 8444
)
$ErrorActionPreference = 'Stop'
$stateDirectory = Join-Path $env:LOCALAPPDATA 'CAT-M-Lab'
try {
    $ruleName = 'CAT-M-Lab-HTTPS'
    $existing = Get-NetFirewallRule -Name $ruleName -ErrorAction SilentlyContinue
    if ($existing) {
        Set-NetFirewallRule -Name $ruleName -Enabled True -Direction Inbound -Action Allow -Profile Any
        $existing | Get-NetFirewallAddressFilter | Set-NetFirewallAddressFilter -LocalAddress $Address -RemoteAddress $AllowedSubnet
        $existing | Get-NetFirewallPortFilter | Set-NetFirewallPortFilter -Protocol TCP -LocalPort $Port
    } else {
        New-NetFirewallRule -Name $ruleName -DisplayName 'CAT-M Lab HTTPS (authenticated LAN)' -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -LocalAddress $Address -RemoteAddress $AllowedSubnet -Profile Any | Out-Null
    }
    @{ status='configured'; local_address=$Address; allowed_subnet=$AllowedSubnet; port=$Port; updated_at=(Get-Date).ToString('o') } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $stateDirectory 'firewall-status.json') -Encoding UTF8
} catch {
    @{ status='failed'; reason='Administrator firewall configuration failed.' } | ConvertTo-Json |
        Set-Content -LiteralPath (Join-Path $stateDirectory 'firewall-status.json') -Encoding UTF8
    throw
}
