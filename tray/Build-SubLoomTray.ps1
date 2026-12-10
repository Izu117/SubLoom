[CmdletBinding()]
param([string]$OutputPath = '')

$ErrorActionPreference = 'Stop'
if (-not $OutputPath) { $OutputPath = Join-Path (Split-Path $PSScriptRoot -Parent) 'SubLoomTray.exe' }
$csc = @(
    "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe"
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $csc) { throw 'Windows .NET Framework C# compiler (csc.exe) was not found.' }

$compilerArgs = @(
    '/nologo', '/target:winexe', '/optimize+', '/codepage:65001', "/out:$OutputPath",
    '/reference:System.Drawing.dll', '/reference:System.Windows.Forms.dll', '/reference:System.Web.Extensions.dll',
    "/win32icon:$(Join-Path $PSScriptRoot 'SubLoom.ico')", (Join-Path $PSScriptRoot 'SubLoomTray.cs')
)
& $csc @compilerArgs
if ($LASTEXITCODE -ne 0) { throw "csc.exe failed compiling SubLoomTray.exe (exit $LASTEXITCODE)." }
$size = (Get-Item -LiteralPath $OutputPath).Length
Write-Host "Built $([IO.Path]::GetFileName($OutputPath)) ($size bytes)" -ForegroundColor Green
