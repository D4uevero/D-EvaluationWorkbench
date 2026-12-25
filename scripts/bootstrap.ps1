param(
    [switch]$SetupOnly,
    [switch]$Check,
    [switch]$ShortcutOnly,
    [switch]$ForceInstall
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
    $shortcutPath = Join-Path $project "PCB Workbench.lnk"
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = $windowedPython
    $shortcut.Arguments = '-I -B "{0}"' -f (Join-Path $PSScriptRoot "launch.pyw")
    $shortcut.WorkingDirectory = $project
    $shortcut.IconLocation = (Join-Path $project "src\pcb_evaluation\pcb-workbench.ico") + ",0"
    $shortcut.Description = "Open PCB Data and Evaluation Workbench"
    $shortcut.Save()
    $shellIntegration = Join-Path $project "src\pcb_evaluation\windows_shell.py"
    Invoke-Python $localPython @("-I", "-B", $shellIntegration, $shortcutPath)
}

function Test-Python([string]$PythonPath, [switch]$Runtime, [switch]$Base) {
    if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
        return $false
    }
    $check = "import struct, sys; sys.exit(not ((3, 11) <= sys.version_info[:2] < (3, 14) and struct.calcsize('P') == 8))"
    if ($Base) {
        # A venv built from Conda still loads Conda's native runtime DLLs.
        $check = "import sys; from pathlib import Path; assert sys.prefix == sys.base_prefix and not (Path(sys.base_prefix) / 'conda-meta').is_dir(); $check"
    }
    if ($Runtime) {
        $runtimeCheck = @'
from pathlib import Path
from importlib.metadata import version
from importlib.util import find_spec
import tomllib
from packaging.requirements import Requirement
from PySide6.QtWidgets import QApplication
from PIL import Image
import numpy

root = Path.cwd().resolve()
metadata = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']
locked = (root / 'requirements-runtime.txt').read_text(encoding='utf-8').splitlines()
requirements = metadata['dependencies'] + [line for line in locked if line.strip() and not line.lstrip().startswith('#')]
for line in requirements:
    requirement = Requirement(line)
    if requirement.marker is None or requirement.marker.evaluate():
        assert requirement.specifier.contains(version(requirement.name))
assert version(metadata['name']) == metadata['version'] and find_spec('torch')
for name in ('pcb_evaluation', 'dataset_manager'):
    assert Path(find_spec(name).origin).resolve().is_relative_to(root / 'src')
'@
        $check = "$runtimeCheck`n$check"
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

if ($ShortcutOnly) {
    New-WorkbenchShortcut
    return
}

function Find-BasePython {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    foreach ($version in @("3.12", "3.13", "3.11")) {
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

function Get-CudaBuild([version]$DriverCuda, [version]$Capability, [string]$RequestedChannel) {
    if ($Capability -ge [version]"7.5") {
        if ($DriverCuda -ge [version]"13.2" -and $RequestedChannel -in @("", "cu132")) {
            return @{ Channel = "cu132"; Torch = "2.15.0"; Vision = "0.29.2" }
        }
        if ($DriverCuda -ge [version]"12.8" -and $RequestedChannel -in @("", "cu128")) {
            return @{ Channel = "cu128"; Torch = "2.11.0"; Vision = "0.26.0" }
        }
    }
    # The CUDA 12.6 build still supports Maxwell, Pascal and Volta.
    if ($DriverCuda -ge [version]"12.6" -and $Capability -ge [version]"5.0" -and
        $Capability -lt [version]"10.0" -and $RequestedChannel -in @("", "cu126")) {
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

function Install-CudaPyTorch([string]$PythonPath, $Gpu, [string]$RequestedChannel) {
    $verify = @'
import torch
import sys
from torchvision.ops import nms

if not torch.cuda.is_available():
    raise RuntimeError('PyTorch cannot access the NVIDIA GPU')
if len(sys.argv) > 1 and sys.argv[1] and ('cu' + torch.version.cuda.replace('.', '')) != sys.argv[1]:
    raise RuntimeError('PyTorch CUDA runtime does not match the selected backend')
boxes = torch.tensor([[0., 0., 8., 8.]], device='cuda:0')
scores = torch.ones(1, device=boxes.device)
if nms(boxes, scores, 0.5).tolist() != [0]:
    raise RuntimeError('torchvision CUDA NMS failed')
print(f'CUDA {torch.version.cuda} ready on {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__}).')
'@
    try {
        $result = & $PythonPath -I -B -c $verify $RequestedChannel 2>$null
        if ($LASTEXITCODE -eq 0 -and -not $ForceInstall) {
            Write-Host $result
            return
        }
    } catch {
        # A new environment or a CPU build needs the CUDA wheels below.
    }
    $build = Get-CudaBuild $Gpu.DriverCuda $Gpu.Capability $RequestedChannel
    $channel = $build.Channel
    Write-Host "Installing CUDA PyTorch ($channel) into the project environment..."
    Invoke-Python $PythonPath @("-I", "-m", "pip", "install", "--only-binary=:all:",
        "--index-url", "https://download.pytorch.org/whl/$channel",
        "torch==$($build.Torch)+$channel", "torchvision==$($build.Vision)+$channel")
    Invoke-Python $PythonPath @("-I", "-B", "-c", $verify, $channel)
}

function Install-CpuPyTorch([string]$PythonPath) {
    $verify = "import torch; from torchvision.ops import nms; assert torch.version.cuda is None; assert nms(torch.tensor([[0.,0.,8.,8.]]),torch.ones(1),0.5).tolist() == [0]"
    try {
        & $PythonPath -I -B -c $verify 2>$null
        if ($LASTEXITCODE -eq 0 -and -not $ForceInstall) {
            return
        }
    } catch {
        # Install the CPU wheels if the environment is missing or currently uses CUDA.
    }
    Invoke-Python $PythonPath @("-I", "-m", "pip", "install", "--only-binary=:all:",
        "--index-url", "https://download.pytorch.org/whl/cpu",
        "torch==2.15.0+cpu", "torchvision==0.29.2+cpu")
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
    $requested = if ($env:DATASET_MANAGER_TORCH_BACKEND) { $env:DATASET_MANAGER_TORCH_BACKEND.Trim().ToLowerInvariant() } else { "" }
    if ($requested -notin @("", "cpu", "cu126", "cu128", "cu132")) {
        throw "DATASET_MANAGER_TORCH_BACKEND must be cpu, cu126, cu128, or cu132."
    }
    if ($requested -eq "cpu") {
        Install-CpuPyTorch $localPython
    } else {
        $gpu = Find-NvidiaGpu
        if ($gpu) {
            Install-CudaPyTorch $localPython $gpu $requested
        } elseif ($requested) {
            throw "The requested CUDA backend needs a compatible NVIDIA GPU."
        } else {
            Install-CpuPyTorch $localPython
        }
    }
}

if (-not $runtimeReady -or ($SetupOnly -and $ForceInstall)) {
    Write-Host "Installing project dependencies into $venv ..."
    $legacyPackageInstalled = Invoke-Python $localPython @("-I", "-B", "-c",
        "from importlib.metadata import distributions; print(any(distributions(name='dataset-manager-local')))")
    if ($legacyPackageInstalled -eq "True") {
        Invoke-Python $localPython @("-I", "-m", "pip", "uninstall", "-y", "dataset-manager-local")
    }
    Invoke-Python $localPython @("-I", "-m", "pip", "install", "-c", (Join-Path $project "requirements-runtime.txt"), "-e", $project)
    if (-not (Test-Python $localPython -Runtime)) {
        Invoke-Python $localPython @("-I", "-B", "-c", "from PySide6.QtWidgets import QApplication; import PIL, numpy, torch, ultralytics")
        throw "The project .venv failed its dependency check. Review the installation output above."
    }
}

if ($SetupOnly -or $Check) {
    Invoke-Python $localPython @("-B", "-c", "from pcb_evaluation.desktop import create_application; from dataset_manager.main import create_window")
    if ($SetupOnly) {
        New-WorkbenchShortcut
    }
} else {
    Invoke-Python $localPython @("-I", "-B", (Join-Path $PSScriptRoot "launch.pyw"))
}
