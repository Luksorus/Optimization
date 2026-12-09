# Run in a fresh PowerShell 7 process: pwsh -File ./verify_behavior.ps1
# Uses the compiler bundled with PowerShell; no NuGet packages are needed.
param([string]$JsonPath, [switch]$UseSdkAssemblies)
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot 'RPKApp4'
if ($UseSdkAssemblies) {
    # Separate contexts allow the two assemblies with the same name to coexist.
    $originalContext = [System.Runtime.Loader.AssemblyLoadContext]::new('Original', $true)
    $refactoredContext = [System.Runtime.Loader.AssemblyLoadContext]::new('Refactored', $true)
    $originalAssembly = $originalContext.LoadFromAssemblyPath((Join-Path $root 'original/bin/Release/net8.0/RPKApp4.dll'))
    $refactoredAssembly = $refactoredContext.LoadFromAssemblyPath((Join-Path $root 'refactored/bin/Release/net8.0/RPKApp4.dll'))
    $originalType = $originalAssembly.GetType('RefactoringExample.Program', $true)
    $refactoredType = $refactoredAssembly.GetType('RefactoringExample.Program', $true)
}
else {
    $original = Get-Content -Raw -LiteralPath (Join-Path $root 'original/Program.cs')
    $refactored = Get-Content -Raw -LiteralPath (Join-Path $root 'refactored/Program.cs')
    # Rename only the baseline namespace so both versions can be loaded together.
    Add-Type -TypeDefinition $original.Replace('namespace RefactoringExample', 'namespace BaselineExample') -IgnoreWarnings -WarningAction SilentlyContinue
    Add-Type -TypeDefinition $refactored
    $originalType = [BaselineExample.Program]
    $refactoredType = [RefactoringExample.Program]
}

function Get-Observation([type]$ProgramType, [string]$Method, [object[]]$Arguments) {
    $writer = [System.IO.StringWriter]::new()
    $previous = [Console]::Out
    $value = $null
    $exception = $null
    try {
        [Console]::SetOut($writer)
        try { $value = $ProgramType.GetMethod($Method).Invoke($null, $Arguments) }
        catch {
            $cause = $_.Exception
            while ($cause.InnerException) { $cause = $cause.InnerException }
            $exception = $cause.GetType().FullName
        }
    }
    finally { [Console]::SetOut($previous) }
    $data = $null
    if ($Arguments.Count -gt 0 -and $Arguments[0] -is [System.Collections.Generic.Dictionary[string, object]]) {
        $data = [ordered]@{}
        foreach ($key in ($Arguments[0].Keys | Sort-Object)) { $data[$key] = $Arguments[0][$key] }
    }
    [ordered]@{ result = $value; output = $writer.ToString(); exception = $exception; data = $data }
}

$cases = @(
    @{ name = 'Full application'; method = 'Main'; args = { ,([object[]]@(,[string[]]@())) } }
    @{ name = 'Valid registration'; method = 'ProcessUserRegistration'; args = { ,([object[]]@( (New-User @{ username = '  JohnDoe  '; email = 'john@example.com' }) )) } }
    @{ name = 'Invalid email registration'; method = 'ProcessUserRegistration'; args = { ,([object[]]@( (New-User @{ username = 'Alice'; email = 'invalid-email' }) )) } }
)
function New-User([hashtable]$Values) {
    $user = [System.Collections.Generic.Dictionary[string, object]]::new()
    foreach ($key in $Values.Keys) { $user.Add($key, $Values[$key]) }
    return ,$user
}
$newUser = ${function:New-User}
$inputs = @(
    @{ name = 'Valid user'; data = @{ username = '  Bob  '; email = 'bob@example.com' } }
    @{ name = 'Missing username'; data = @{ email = 'x@y' } }
    @{ name = 'Null username'; data = @{ username = $null; email = 'x@y' } }
    @{ name = 'Empty username'; data = @{ username = ''; email = 'x@y' } }
    @{ name = 'Whitespace username'; data = @{ username = '   '; email = 'x@y' } }
    @{ name = 'Missing email'; data = @{ username = 'Alice' } }
    @{ name = 'Null email'; data = @{ username = 'Alice'; email = $null } }
    @{ name = 'Invalid email'; data = @{ username = 'Alice'; email = 'invalid-email' } }
    @{ name = 'Minimal accepted email'; data = @{ username = 'Bob'; email = '@' } }
    @{ name = 'Turkish casing'; data = @{ username = ' I '; email = 'i@example.com' }; culture = 'tr-TR' }
)
foreach ($inputCase in $inputs) {
    $data = $inputCase.data
    $factory = { ,([object[]]@( (& $newUser $data) )) }.GetNewClosure()
    $cases += @{ name = $inputCase.name; method = 'ValidateUser'; args = $factory; culture = $inputCase.culture }
}
foreach ($email in @($null, '', '   ', '@', 'invalid-email', 'test@example.com')) {
    $emailValue = $email
    $cases += @{ name = "IsValidEmail [$email]"; method = 'IsValidEmail'; args = { ,([object[]]@( $emailValue )) }.GetNewClosure() }
}
foreach ($inputValue in @($null, '', 'a', 'ab', 'abc', '   ')) {
    $textValue = $inputValue
    $cases += @{ name = "ChkUsrInpt [$inputValue]"; method = 'ChkUsrInpt'; args = { ,([object[]]@( $textValue )) }.GetNewClosure() }
}
$results = @()
foreach ($case in $cases) {
    $previousCulture = [System.Globalization.CultureInfo]::CurrentCulture
    try {
        if ($case.culture) { [System.Globalization.CultureInfo]::CurrentCulture = [System.Globalization.CultureInfo]::GetCultureInfo($case.culture) }
        $before = Get-Observation $originalType $case.method (& $case.args)
        $after = Get-Observation $refactoredType $case.method (& $case.args)
        $passed = ($before | ConvertTo-Json -Depth 10 -Compress) -ceq ($after | ConvertTo-Json -Depth 10 -Compress)
        $results += [ordered]@{ name = $case.name; passed = $passed; original = $before; refactored = $after }
        Write-Host "$(if ($passed) { 'PASS' } else { 'FAIL' }) $($case.name)"
    }
    finally { [System.Globalization.CultureInfo]::CurrentCulture = $previousCulture }
}
if ($JsonPath) { $results | ConvertTo-Json -Depth 15 | Set-Content -LiteralPath $JsonPath -Encoding utf8 }
$failures = @($results | Where-Object { -not $_.passed })
Write-Host "$($results.Count - $failures.Count)/$($results.Count) scenarios passed."
if ($failures.Count) { throw 'Refactoring changed observable behavior.' }
