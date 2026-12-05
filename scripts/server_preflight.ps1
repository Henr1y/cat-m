# Read-only inventory. Run ON THE NEW WORKSTATION; this does not install services.
$ErrorActionPreference = 'Stop'
$operatingSystem = Get-CimInstance Win32_OperatingSystem
$processors = @(Get-CimInstance Win32_Processor | ForEach-Object {
    @{ name=$_.Name.Trim(); cores=$_.NumberOfCores; logical_processors=$_.NumberOfLogicalProcessors }
})
$graphics = @(Get-CimInstance Win32_VideoController | ForEach-Object {
    @{ name=$_.Name; driver_version=$_.DriverVersion }
})
$interfaces = @(Get-NetIPConfiguration | Where-Object { $_.IPv4Address } | ForEach-Object {
    @{ interface=$_.InterfaceAlias
       ipv4=@($_.IPv4Address | ForEach-Object { @{ address=$_.IPAddress; prefix_length=$_.PrefixLength } })
       default_gateway=@($_.IPv4DefaultGateway | ForEach-Object { $_.NextHop }) }
})
$tools = @{}
foreach ($toolName in @('git','conda','python','ssh','nvidia-smi')) {
    $tools[$toolName] = [bool](Get-Command $toolName -ErrorAction SilentlyContinue)
}
$sshService = Get-Service -Name sshd -ErrorAction SilentlyContinue
$drives = @(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | ForEach-Object {
    @{ drive=$_.DeviceID; capacity_gib=[math]::Round($_.Size / 1GB, 1)
       free_gib=[math]::Round($_.FreeSpace / 1GB, 1) }
})
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
$report = @{
    schema='CAT-M-Server-Preflight/1.0'
    os=$operatingSystem.Caption
    os_version=$operatingSystem.Version
    memory_gib=[math]::Round($operatingSystem.TotalVisibleMemorySize / 1MB, 1)
    processors=$processors
    graphics=$graphics
    interfaces=$interfaces
    local_drives=$drives
    tools_available=$tools
    openssh_server_status= $(if ($sshService) { [string]$sshService.Status } else { 'not_installed' })
    current_shell_is_admin=$principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    scope='Local inventory only. Public reachability and remote client connectivity are unverified.'
}
$report | ConvertTo-Json -Depth 6
