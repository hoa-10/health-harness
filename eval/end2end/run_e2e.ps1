param(
    [string]$Results = "ninerouter_auto_harness.jsonl",
    [int]$PerCategory = 10000,
    [string]$RunName = "harmness-auto-4k",
    [ValidateRange(1, 5)]
    [int]$Workers = 4,
    [string]$Python = "",
    [switch]$RerunFailed
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$Host.UI.RawUI.WindowTitle = $RunName

function Test-PythonExecutable([string]$Candidate) {
    if (-not $Candidate) { return $false }
    try {
        & $Candidate --version *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

if ($Python) {
    if (-not (Test-PythonExecutable $Python)) {
        throw "Configured Python interpreter is not executable: $Python"
    }
} else {
    $Candidates = @()
    if ($env:CONDA_PREFIX) { $Candidates += (Join-Path $env:CONDA_PREFIX "python.exe") }
    $Candidates += (Join-Path $Root ".venv\Scripts\python.exe")
    $CommandPython = Get-Command python -ErrorAction SilentlyContinue
    if ($CommandPython) { $Candidates += $CommandPython.Source }
    $Python = $Candidates | Where-Object { Test-PythonExecutable $_ } | Select-Object -First 1
    if (-not $Python) {
        throw "No working Python interpreter found. Activate the project environment or pass -Python C:\path\to\python.exe."
    }
}

$Log = Join-Path $Root ("eval\end2end\" + [IO.Path]::GetFileNameWithoutExtension($Results) + ".log")
$started = Get-Date -Format "yyyy-MM-ddTHH:mm:ssK"
"[$started] [$RunName] starting/resuming with $Workers workers -> $Results" |
    Tee-Object -FilePath $Log -Append

$EvalArgs = @(
    "-u", "eval\end2end\eval_e2e.py",
    "--results", $Results,
    "--per-category", $PerCategory,
    "--modes", "harness",
    "--workers", $Workers,
    "--inner-parallel", "1",
    "--run-name", $RunName,
    "--offline"
)
if ($RerunFailed) { $EvalArgs += "--rerun-failed" }

& $Python @EvalArgs 2>&1 | Tee-Object -FilePath $Log -Append

if ($LASTEXITCODE -ne 0) {
    throw "Benchmark exited with code $LASTEXITCODE. Run the same command to resume."
}

$finished = Get-Date -Format "yyyy-MM-ddTHH:mm:ssK"
"[$finished] [$RunName] finished" | Tee-Object -FilePath $Log -Append
