param(
    [switch]$SetupOnly,
    [switch]$Check,
    [switch]$ShortcutOnly
)

$ErrorActionPreference = "Stop"
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$venv = Join-Path $project ".venv"
$localPython = Join-Path $venv "Scripts\python.exe"
$env:PCB_EVALUATION_HOME = $project
$env:PYTHONPATH = Join-Path $project "src"

function New-WorkbenchShortcut {
    $windowedPython = Join-Path $venv "Scripts\pythonw.exe"
    if (-not (Test-Path -LiteralPath $windowedPython -PathType Leaf)) {
        throw "The project .venv is not ready. Run setup_environment.bat first."
    }
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut((Join-Path $project "PCB Workbench.lnk"))
    $shortcut.TargetPath = $windowedPython
    $shortcut.Arguments = '-I -B "{0}"' -f (Join-Path $PSScriptRoot "launch.pyw")
    $shortcut.WorkingDirectory = $project
    $shortcut.Description = "Open PCB Data and Evaluation Workbench"
    $shortcut.Save()
}

if ($ShortcutOnly) {
    New-WorkbenchShortcut
    return
}

function Test-Python([string]$PythonPath, [switch]$Runtime, [switch]$Base) {
    if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
        return $false
    }
    $check = "import struct, sys; sys.exit(not ((3, 11) <= sys.version_info[:2] < (3, 15) and struct.calcsize('P') == 8))"
    if ($Base) {
        # A venv built from Conda still loads Conda's native runtime DLLs.
        $check = "import sys; from pathlib import Path; assert sys.prefix == sys.base_prefix and not (Path(sys.base_prefix) / 'conda-meta').is_dir(); $check"
    }
    if ($Runtime) {
        $check = "from PySide6.QtWidgets import QApplication; from PIL import Image; import numpy; from importlib.util import find_spec; assert find_spec('ultralytics') and find_spec('torch'); $check"
    }
    try {
        & $PythonPath -I -B -c $check 2>$null
        return $LASTEXITCODE -eq 0
    }
    catch {
        return $false
    }
}

function Invoke-Python([string]$PythonPath, [string[]]$Arguments) {
    & $PythonPath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE."
    }
}

function Find-BasePython {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    foreach ($version in @("3.12", "3.13", "3.11", "3.14")) {
        if ($launcher) {
            try {
                $path = & $launcher.Source "-$version" -I -B -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $path -and (Test-Python $path.Trim() -Base)) {
                    return $path.Trim()
                }
            } catch {
                # The launcher may not know about a newly installed interpreter yet.
            }
        }
        if ($env:LOCALAPPDATA) {
            $path = Join-Path $env:LOCALAPPDATA "Programs\Python\Python$($version.Replace('.', ''))\python.exe"
            if (Test-Python $path -Base) {
                return $path
            }
        }
    }
    $command = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($command -and (Test-Python $command.Source -Base)) {
        return $command.Source
    }
}

function Get-CudaBuild([version]$DriverCuda, [version]$Capability) {
    if ($Capability -ge [version]"7.5") {
        if ($DriverCuda -ge [version]"13.2") {
            return @{ Channel = "cu132"; Torch = "2.15.0"; Vision = "0.29.1" }
        }
        if ($DriverCuda -ge [version]"12.8") {
            return @{ Channel = "cu128"; Torch = "2.11.0"; Vision = "0.26.0" }
        }
    }
    # The CUDA 12.6 build still supports Maxwell, Pascal and Volta.
    if ($DriverCuda -ge [version]"12.6" -and $Capability -ge [version]"5.0" -and $Capability -lt [version]"10.0") {
        return @{ Channel = "cu126"; Torch = "2.14.0"; Vision = "0.29.0" }
    }
    throw "No supported CUDA build for GPU capability $Capability and driver CUDA $DriverCuda. Update the NVIDIA driver and rerun setup_environment.bat."
}

function Find-NvidiaGpu {
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    $smiPath = if ($smi) { $smi.Source } else { Join-Path $env:ProgramFiles "NVIDIA Corporation\NVSMI\nvidia-smi.exe" }
    if (Test-Path -LiteralPath $smiPath -PathType Leaf) {
        $report = (& $smiPath 2>$null) -join "`n"
        if ($LASTEXITCODE -eq 0 -and $report -match 'CUDA (?:UMD )?Version:\s*(\d+\.\d+)') {
            $driverCuda = [version]$Matches[1]
            $capability = & $smiPath --id=0 --query-gpu=compute_cap --format=csv,noheader,nounits 2>$null
            if ($LASTEXITCODE -eq 0 -and $capability -match '^\s*\d+\.\d+\s*$') {
                return @{ DriverCuda = $driverCuda; Capability = [version]$capability.Trim() }
            }
            throw "The NVIDIA driver did not report the GPU compute capability. Update the driver and rerun setup_environment.bat."
        }
    }
    $adapter = Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match 'NVIDIA' -or $_.PNPDeviceID -match '^PCI\\VEN_10DE' } |
        Select-Object -First 1
    if ($adapter) {
        throw "An NVIDIA graphics adapter was found but its CUDA driver is not ready. Install or update the NVIDIA driver and rerun setup_environment.bat."
    }
}

function Install-CudaPyTorch([string]$PythonPath, $Gpu) {
    $verify = @'
import torch
from torchvision.ops import nms

if not torch.cuda.is_available():
    raise RuntimeError('PyTorch cannot access the NVIDIA GPU')
boxes = torch.tensor([[0., 0., 8., 8.]], device='cuda:0')
scores = torch.ones(1, device=boxes.device)
if nms(boxes, scores, 0.5).tolist() != [0]:
    raise RuntimeError('torchvision CUDA NMS failed')
print(f'CUDA {torch.version.cuda} ready on {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__}).')
'@
    try {
        $result = & $PythonPath -I -B -c $verify 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Host $result
            return
        }
    } catch {
        # A new environment or a CPU build needs the CUDA wheels below.
    }
    $build = Get-CudaBuild $Gpu.DriverCuda $Gpu.Capability
    $channel = $build.Channel
    Write-Host "Installing CUDA PyTorch ($channel) into the project environment..."
    Invoke-Python $PythonPath @("-I", "-m", "pip", "install", "--only-binary=:all:",
        "--index-url", "https://download.pytorch.org/whl/$channel",
        "torch==$($build.Torch)+$channel", "torchvision==$($build.Vision)+$channel")
    Invoke-Python $PythonPath @("-I", "-B", "-c", $verify)
}

Set-Location -LiteralPath $project
$runtimeReady = Test-Python $localPython -Runtime
if (-not $runtimeReady) {
    if ($Check -or -not $SetupOnly) {
        throw "The project .venv is not ready. Run setup_environment.bat first."
    }
    if (-not (Test-Python $localPython)) {
        $basePython = Find-BasePython
        if (-not $basePython) {
            $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
            if (-not $winget) {
                throw "WinGet is unavailable. Install 64-bit Python 3.12 from python.org, then run setup_environment.bat again."
            }
            Write-Host "Installing Python 3.12 for the current Windows user..."
            & $winget.Source install --id Python.Python.3.12 --exact --source winget --scope user
            if ($LASTEXITCODE -ne 0) {
                throw "WinGet could not install Python 3.12. Review the output above, then run setup_environment.bat again."
            }
            $basePython = Find-BasePython
            if (-not $basePython) {
                throw "Python was installed but could not be found. Reopen setup_environment.bat."
            }
        }
        Write-Host "Creating project environment at $venv ..."
        Invoke-Python $basePython @("-I", "-m", "venv", $venv)
    }
}

if ($SetupOnly) {
    $gpu = Find-NvidiaGpu
    if ($gpu) {
        Install-CudaPyTorch $localPython $gpu
    }
}

if (-not $runtimeReady) {
    Write-Host "Installing project dependencies into $venv ..."
    Invoke-Python $localPython @("-I", "-m", "pip", "install", $project)
    if (-not (Test-Python $localPython -Runtime)) {
        Invoke-Python $localPython @("-I", "-B", "-c", "from PySide6.QtWidgets import QApplication; import PIL, numpy, torch, ultralytics")
        throw "The project .venv failed its dependency check. Review the installation output above."
    }
}

if ($SetupOnly -or $Check) {
    Invoke-Python $localPython @("-B", "-c", "from pcb_evaluation.desktop import create_application")
    if ($SetupOnly) {
        New-WorkbenchShortcut
    }
} else {
    Invoke-Python $localPython @("-I", "-B", (Join-Path $PSScriptRoot "launch.pyw"))
}
