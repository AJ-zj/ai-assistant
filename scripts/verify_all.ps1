# One-click local acceptance check for Sterlet (zero paid API calls)
param(
    [switch]$SkipE2E
)

$ErrorActionPreference = "Stop"
$python = if (Test-Path "C:\Python314\python.exe") { "C:\Python314\python.exe" } else { "python" }
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

$results = @()
function Run-Step([string]$Name, [scriptblock]$Action) {
    Write-Host "`n==> $Name" -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Action
    if ($LASTEXITCODE -ne 0) {
        $script:results += [pscustomobject]@{ Step = $Name; Status = "FAIL"; Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1) }
        throw "Step failed: $Name (exit $LASTEXITCODE)"
    }
    $script:results += [pscustomobject]@{ Step = $Name; Status = "PASS"; Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1) }
}

try {
    Run-Step "Python unittest suite" { & $python -m unittest discover -s tests -p "test_*.py" }
    Run-Step "Node unit tests" { node --test tests\chat_export.test.mjs tests\knowledge.test.mjs }
    Run-Step "Frontend JS syntax check" {
        foreach ($f in @("webui\static\app.js", "webui\static\chat.js", "webui\static\chat-export.js", "webui\static\harness.js", "webui\static\knowledge.js", "webui\static\memory.js", "webui\static\recorder.js")) {
            if (Test-Path $f) {
                node --check $f
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }
        }
    }
    Run-Step "Offline strict CI gates (eval.run_eval --strict)" { & $python -m eval.run_eval --strict | Out-Null }
    Run-Step "Offline ablation (eval.ablation_eval --offline)" { & $python -m eval.ablation_eval --offline | Out-Null }
    Run-Step "Demo sandbox smoke check" { & $python scripts\demo_sandbox.py --smoke }
    if (-not $SkipE2E) {
        Run-Step "Playwright E2E browser regression" { & $python scripts\e2e_playwright.py }
    }
    Write-Host "`n=== All Checks Passed ===" -ForegroundColor Green
    $results | Format-Table -AutoSize
} finally {
    Pop-Location
}
