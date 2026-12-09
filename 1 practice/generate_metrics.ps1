# Syntax metrics using the Roslyn compiler bundled with PowerShell 7.
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition 'internal class MetricsCompilerWarmup {}'
$metrics = [ordered]@{}
foreach ($version in @('original', 'refactored')) {
    $path = Join-Path $PSScriptRoot "RPKApp4/$version/Program.cs"
    $text = Get-Content -Raw -LiteralPath $path
    $tree = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText($text)
    $root = $tree.GetRoot()
    $methods = @($root.DescendantNodes() | Where-Object { $_ -is [Microsoft.CodeAnalysis.CSharp.Syntax.MethodDeclarationSyntax] })
    $details = @()
    foreach ($method in $methods) {
        $span = $tree.GetLineSpan($method.Span)
        # Explicit convention: M = 1 + if/for/foreach/while/do/catch/case/
        # conditional expression/&&/||. Includes nested lambdas in the method.
        $decisions = 0
        foreach ($node in $method.DescendantNodes()) {
            if ($node.GetType().Name -in @('IfStatementSyntax', 'ForStatementSyntax', 'ForEachStatementSyntax', 'WhileStatementSyntax', 'DoStatementSyntax', 'CatchClauseSyntax', 'CaseSwitchLabelSyntax', 'CasePatternSwitchLabelSyntax', 'ConditionalExpressionSyntax')) { $decisions++ }
            if ($node -is [Microsoft.CodeAnalysis.CSharp.Syntax.BinaryExpressionSyntax] -and $node.OperatorToken.Text -in @('&&', '||')) { $decisions++ }
        }
        $details += [ordered]@{
            name = "$($method.Parent.Identifier.ValueText).$($method.Identifier.ValueText)"
            lines = $span.EndLinePosition.Line - $span.StartLinePosition.Line + 1
            cyclomatic_estimate = 1 + $decisions
        }
    }
    $metrics[$version] = [ordered]@{
        total_lines = [System.IO.File]::ReadAllLines($path).Count
        method_count = $methods.Count
        constructor_count = @($root.DescendantNodes() | Where-Object { $_ -is [Microsoft.CodeAnalysis.CSharp.Syntax.ConstructorDeclarationSyntax] }).Count
        max_method_lines = ($details | ForEach-Object { $_.lines } | Measure-Object -Maximum).Maximum
        methods = $details
    }
}
$metrics | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'metrics.json') -Encoding utf8
$metrics | ConvertTo-Json -Depth 10

