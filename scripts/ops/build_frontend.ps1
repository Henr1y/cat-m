<#
.SYNOPSIS
Build the Vite + TypeScript + React frontend into `frontend/dist/` for FastAPI static hosting.
#>
$ErrorActionPreference = "Stop"
$FrontendDir = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "frontend"
Push-Location $FrontendDir
try {
    & "C:\Program Files\nodejs\npm.cmd" install --no-audit --no-fund
    if (Test-Path "node_modules\esbuild\install.js") {
        & node "node_modules\esbuild\install.js"
    }
    & "C:\Program Files\nodejs\npm.cmd" run build
    Write-Host "Frontend built successfully at $FrontendDir\dist"
} finally {
    Pop-Location
}
