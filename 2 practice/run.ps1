param([ValidateSet('Test', 'Benchmark')][string]$Mode = 'Benchmark')
$ErrorActionPreference = 'Stop'
$project = Join-Path $PSScriptRoot 'validation/Validation.csproj'
& dotnet build $project --configuration Release --nologo --maxcpucount:1 -p:UseSharedCompilation=false -nodeReuse:false
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
$assembly = Join-Path $PSScriptRoot 'validation/bin/Release/net8.0/Validation.dll'
$modeArgument = if ($Mode -eq 'Benchmark') { '--benchmark' } else { '--test' }
& dotnet $assembly $modeArgument --output $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Validation failed.' }
