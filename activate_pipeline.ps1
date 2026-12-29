<#
.SYNOPSIS
    Activate the pipeline's conda environment and move into the pipeline folder.

.DESCRIPTION
    Asks for the pipeline folder (Enter = the folder this script is in) and checks that it exists. If it does, the
    script finds conda (no `conda init` needed), activates the environment, changes into the folder and prints a
    short Python / CUDA check. If the folder does not exist, it prints a warning and changes nothing.

    Dot-source it so the activation stays in your terminal:

        . .\activate_pipeline.ps1
        . .\activate_pipeline.ps1 -Path "D:\Goji\Doctor_VLM\Doctor-Handwriting-Code-Pipeline" -EnvName doctor_vlm

    On a fresh Windows install, allow local scripts once:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

.PARAMETER Path
    Pipeline folder. Asked interactively when omitted.
.PARAMETER EnvName
    Conda environment name (default doctor_vlm).
.PARAMETER SkipCheck
    Skip the Python / torch / CUDA check at the end.
#>
param(
    [string]$Path,
    [string]$EnvName = "doctor_vlm",
    [switch]$SkipCheck
)

function Find-CondaExe {
    # conda.exe from PATH, from an earlier activation, or from the usual install folders.
    $cmd = Get-Command conda.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    if ($env:CONDA_EXE -and (Test-Path $env:CONDA_EXE)) { return $env:CONDA_EXE }
    $roots = @("$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3", "$env:USERPROFILE\miniforge3",
               "$env:LOCALAPPDATA\miniconda3", "$env:LOCALAPPDATA\anaconda3", "$env:LOCALAPPDATA\miniforge3",
               "C:\ProgramData\miniconda3", "C:\ProgramData\anaconda3", "C:\ProgramData\miniforge3")
    foreach ($root in $roots) {
        $exe = Join-Path $root "Scripts\conda.exe"
        if (Test-Path $exe) { return $exe }
    }
    return $null
}

function Resolve-PipelineSetup {
    # Checks only; returns @{Path; CondaExe; EnvExists} or $null after printing a warning.
    param([string]$Path, [string]$EnvName, [string]$DefaultPath)

    if (-not $Path) {
        $Path = Read-Host "Pipeline folder path (Enter = $DefaultPath)"
        if (-not $Path) { $Path = $DefaultPath }
    }
    $Path = $Path.Trim().Trim('"').Trim("'")
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        Write-Warning "The path '$Path' does not exist. Nothing was activated."
        return $null
    }
    $Path = (Resolve-Path -LiteralPath $Path).Path
    if (-not (Test-Path (Join-Path $Path "main.py"))) {
        Write-Warning "'$Path' exists but has no main.py; it may not be the pipeline folder. Continuing anyway."
    }

    $condaExe = Find-CondaExe
    if (-not $condaExe) {
        Write-Warning "conda was not found. Install Miniconda or Anaconda, or add its Scripts folder to PATH."
        return $null
    }
    $envs = (& $condaExe env list --json | ConvertFrom-Json).envs
    $exists = [bool]($envs | Where-Object { (Split-Path $_ -Leaf) -eq $EnvName })
    return @{ Path = $Path; CondaExe = $condaExe; EnvExists = $exists }
}

$__setup = Resolve-PipelineSetup -Path $Path -EnvName $EnvName `
    -DefaultPath $(if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path })
Remove-Item Function:\Resolve-PipelineSetup, Function:\Find-CondaExe -ErrorAction SilentlyContinue

if ($__setup) {
    # Run at the script's top level: when dot-sourced, the `conda` command and the (env) prompt that the hook defines
    # stay in your terminal. This is the hook `conda init powershell` would put in the profile.
    (& $__setup.CondaExe "shell.powershell" "hook") | Out-String | Invoke-Expression
    Set-Location -LiteralPath $__setup.Path

    if (-not $__setup.EnvExists) {
        Write-Warning "Conda environment '$EnvName' does not exist. Create it first (README, Installation):"
        Write-Host "  conda create -n $EnvName python=3.11 -y"
        Write-Host "  conda activate $EnvName"
        Write-Host "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        Write-Host "  pip install -r requirements.txt"
    }
    else {
        conda activate $EnvName
        Write-Host "Activated '$EnvName' in $($__setup.Path)" -ForegroundColor Green
        if (-not $SkipCheck) {
            python -c "import sys, torch; print('python', sys.version.split()[0], '|', sys.executable); print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "The environment's Python could not import torch. Reinstall it (README, Installation)."
            }
        }
    }
}
# Dot-sourcing puts the parameters in your session; don't leave them behind.
Remove-Variable __setup, Path, EnvName, SkipCheck -ErrorAction SilentlyContinue
