# tools/vendor_python.ps1 - Python vendor plan/exec (D2, T3). ASCII-only (PS5.1 GBK safety).
# T3: execution mode implemented on top of the original PlanOnly stub.
# Plan: python.org embeddable zip + pip install --target (core deps). rvc.cmd already supports python\python.exe.
#
# T3 design (way A: pip install --target, self-contained dir copied into the package):
#   Default output: <root>\_pkg\vendor\python\  (embeddable python.exe + Lib\site-packages).
#   rvc.cmd looks for "python\python.exe" at package root; package_vulkan.ps1 copies
#   this vendor dir to the package root as "python\" (T3), so the dist is run-out-of-box.
#
# T3 switches:
#   -PlanOnly            keep original behavior: print plan only, exit 0
#   -SkipEmbed           skip python.org embeddable download; only pip install --target
#                        the deps into OutDir (flat site-packages; needs host python +
#                        PYTHONPATH at runtime). Used for light tests / host-python mode.
#   -IncludeAV           add av (optional, audio format conversion)
#   -IncludeNumba        add numba (optional kernels; big: llvmlite ~120MB, default off)
#   -IncludeWebUI        add fastapi/uvicorn/pydantic-v1 (webui mode = python -m runtime.api)
#                        DEFAULT ON: rvc.cmd default mode is webui, package must launch
#                        out-of-box. Gradio NOT included: root webui.py (gradio) is
#                        excluded from the package (package_vulkan.ps1), rvc.cmd webui
#                        goes through runtime/api.py which imports fastapi+uvicorn only.
#   -Force               re-download / re-install even if OutDir exists
#   -PipPython           host python used when SkipEmbed (default: .venv\Scripts\python.exe)
#   -TmpDir              work dir for downloads/pip temp (default: system TEMP = C:\...\Temp;
#                        set to a roomy drive when the system drive is nearly full).
#
# Version pins (verified against .venv pip list on 2026-xx, rt_arch sec5):
#   numpy==2.4.6 scipy==1.17.1 soundfile==0.14.0 packaging  (core)
#   av==15.1.0 (opt)  numba==0.67.0 (opt)
#   fastapi==0.99.0 uvicorn==0.22.0 pydantic==1.10.13 (webui, per requirements-vulkan.txt:
#   fastapi>=0.88.0,<0.100 / uvicorn>=0.20.0,<0.23 / pydantic>=1.10.13,<2 - pydantic v1
#   because fastapi <0.100 requires pydantic v1)
#   faiss / cffi: NOT vendored - faiss forbidden by runtime (zero-faiss design),
#   cffi has no hard import point (engine uses ctypes direct call).
param(
  [switch]$PlanOnly = $true,
  [string]$PythonVersion = "3.11.9",
  [string]$Arch = "amd64",
  [string]$OutDir = "_pkg\vendor\python",
  [switch]$SkipEmbed,
  [switch]$IncludeAV,
  [switch]$IncludeNumba,
  [switch]$IncludeWebUI,
  [switch]$Force,
  [string]$PipPython = "",
  [string]$TmpDir = ""
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Split-Path -Parent $PSScriptRoot

# T3: pip/get-pip need scratch space; when the system drive is nearly full
# (C:\...\Temp), point work to a roomy drive (set TMP/TEMP for the child pythons).
if ($TmpDir) {
  $null = New-Item -ItemType Directory -Force -Path $TmpDir
  $env:TMP = $TmpDir
  $env:TEMP = $TmpDir
}

$coreDeps = @("numpy==2.4.6", "scipy==1.17.1", "soundfile==0.14.0", "packaging")
$webuiDeps = @("fastapi==0.99.0", "uvicorn==0.22.0", "pydantic==1.10.13")
$optDeps  = @("av==15.1.0", "numba==0.67.0")   # T3: av / numba are optional
$forbidden = @("faiss", "cffi")                # T3: never vendored (see header)

# T3 webui deps are DEFAULT ON: rvc.cmd default mode is webui -> python -m runtime.api,
# and the package must launch out-of-box. -IncludeWebUI:$false opts out explicitly.
if ($PSBoundParameters.ContainsKey('IncludeWebUI') -and -not $IncludeWebUI) {
  $webuiDeps = @()   # explicit opt-out via -IncludeWebUI:$false
}

function Resolve-OutDir {
  if ([System.IO.Path]::IsPathRooted($OutDir)) { return $OutDir }
  return (Join-Path $root $OutDir)
}

function Plan {
  Write-Host "== Python Vendor Plan (PlanOnly, no download) =="
  Write-Host "Target dir : $root\$OutDir\python.exe (rvc.cmd compatible when copied to package root as python\)"
  Write-Host "Plan       : python.org embeddable zip $PythonVersion ($Arch) + pip install --target"
  Write-Host "Core deps  : $($coreDeps -join ', ')"
  Write-Host "WebUI deps : $($webuiDeps -join ', ')  (default ON for rvc.cmd webui mode)"
  Write-Host "Opt deps   : $($optDeps -join ', ')  (off by default; -IncludeAV / -IncludeNumba)"
  Write-Host "Forbidden  : $($forbidden -join ', ') (runtime red line, never vendor)"
  Write-Host "Est size   : ~11MB (python) + 200-300MB (deps)"
  Write-Host "Steps      : 1) download embeddable zip  2) unzip to $OutDir  3) python\python.exe get-pip"
  Write-Host "             4) pip install --target <OutDir>\Lib\site-packages core deps"
  Write-Host "             5) optional deps as needed  6) package_vulkan.ps1 copies <OutDir> into dist as python\"
  Write-Host "Verify     : <OutDir>\python.exe -c \"import numpy, scipy, soundfile\" (at project root)"
  Write-Host "Note       : runtime FORBIDS torch/transformers/librosa/faiss (red line); never vendor them."
  Write-Host "T3         : use -PlanOnly:$false to execute. -SkipEmbed for host-python flat mode."
}
if ($PlanOnly) { Plan; exit 0 }

# ---- T3 execution mode ------------------------------------------------------
$outAbs = Resolve-OutDir
if (Test-Path $outAbs) {
  if (-not $Force) { throw "OutDir already exists: $outAbs (use -Force to rebuild)" }
  Remove-Item -LiteralPath $outAbs -Recurse -Force
}
$null = New-Item -ItemType Directory -Force -Path $outAbs

$deps = @($coreDeps)
if ($IncludeAV)    { $deps += "av==15.1.0" }
if ($IncludeNumba) { $deps += "numba==0.67.0" }
$deps += $webuiDeps   # T3: webui mode (rvc.cmd default) needs fastapi/uvicorn/pydantic-v1

# pick pip host: ONLY needed for -SkipEmbed flat mode. Full (embeddable) mode uses
# the vendor python.exe itself everywhere, so this must NOT resolve before unzip
# (would fall back to .venv and pollute it - T3 fixed root cause).
$hostPy = ""
if ($PipPython) { $hostPy = $PipPython }

if (-not $SkipEmbed) {
  # --- full mode: python.org embeddable zip + get-pip + pip install --target ---
  $zipUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-$Arch.zip"
  $zipFile = Join-Path $outAbs "python-embed.zip"
  $getPip = Join-Path $outAbs "get-pip.py"
  Write-Host "== [1/5] download embeddable zip: $zipUrl"
  Invoke-WebRequest -Uri $zipUrl -OutFile $zipFile -UseBasicParsing
  Write-Host "== [2/5] unzip to $outAbs"
  Expand-Archive -LiteralPath $zipFile -DestinationPath $outAbs -Force
  Remove-Item -LiteralPath $zipFile -Force

  # embeddable python: rewrite _pth so stdlib zip + site ARE importable.
  # Default pythonNNN._pth first line is "python311.zip"; keep that exact name.
  $pth = Get-ChildItem -LiteralPath $outAbs -Filter "python*._pth" | Select-Object -First 1
  if (-not $pth) { throw "python*._pth not found after unzip" }
  $zipName = Split-Path $pth.Name -Leaf  # "python311._pth" -> "python311._pth"; use fixed name below
  $zipName = "python$($PythonVersion.Split('.')[0])$($PythonVersion.Split('.')[1]).zip"
  Set-Content -LiteralPath $pth.FullName -Value @(
    $zipName,
    ".",
    "Lib\site-packages",
    "import site"
  ) -Encoding ascii
  Write-Host "== [3/5] get-pip (into embeddable python)"
  Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip -UseBasicParsing
  $embedPy = Join-Path $outAbs "python.exe"
  $oldEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"  # pip warnings go to stderr
  & $embedPy $getPip --no-warn-script-location
  $ErrorActionPreference = $oldEAP
  if ($LASTEXITCODE -ne 0) { throw "get-pip failed (exit $LASTEXITCODE)" }
  Remove-Item -LiteralPath $getPip -Force

  $sitePkgs = Join-Path $outAbs "Lib\site-packages"
  Write-Host "== [4/5] pip install --target $sitePkgs : $($deps -join ' ')"
  $oldEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  & $embedPy -m pip install --target $sitePkgs --no-warn-script-location --disable-pip-version-check $deps
  $installExit = $LASTEXITCODE
  $ErrorActionPreference = $oldEAP
  if ($installExit -ne 0) { throw "pip install failed (exit $installExit)" }
  $verifyPy = $embedPy
  $manifestTarget = $sitePkgs
  $manifestMode = "full (embeddable python + Lib\site-packages)"
} else {
  # --- light mode: flat --target dir (host python + PYTHONPATH) ---
  if (-not $hostPy) {
    if (Test-Path (Join-Path $root ".venv\Scripts\python.exe")) { $hostPy = Join-Path $root ".venv\Scripts\python.exe" }
    elseif (Get-Command python -ErrorAction SilentlyContinue) { $hostPy = (Get-Command python).Source }
    else { throw "no host python for -SkipEmbed mode; provide -PipPython" }
  }
  Write-Host "== [1/2] pip install --target $outAbs : $($deps -join ' ')"
  $oldEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  & $hostPy -m pip install --target $outAbs --no-warn-script-location --disable-pip-version-check $deps
  $installExit = $LASTEXITCODE
  $ErrorActionPreference = $oldEAP
  if ($installExit -ne 0) { throw "pip install failed (exit $installExit)" }
  $verifyPy = $hostPy
  $manifestTarget = $outAbs
  $manifestMode = "flat (host python + PYTHONPATH=$outAbs)"
}

# ---- manifest ---------------------------------------------------------------
Write-Host "== [5/5] verify import + write vendor_manifest.txt"
$oldPath = $env:PYTHONPATH
if ($SkipEmbed) { $env:PYTHONPATH = $outAbs }
$verifyCode = "import numpy, scipy, soundfile, packaging; print('numpy', numpy.__version__); print('scipy', scipy.__version__); print('soundfile', soundfile.__version__); print('packaging', packaging.__version__)"
if ($IncludeAV)    { $verifyCode += "; import av; print('av', av.__version__)" }
if ($IncludeNumba) { $verifyCode += "; import numba; print('numba', numba.__version__)" }
if ($webuiDeps.Count) { $verifyCode += "; import fastapi, uvicorn, pydantic; print('fastapi', fastapi.__version__); print('uvicorn', uvicorn.__version__); print('pydantic', pydantic.VERSION)" }
Write-Host "verify via: $verifyPy"
& $verifyPy -c $verifyCode
if ($LASTEXITCODE -ne 0) { throw "import verification FAILED (exit $LASTEXITCODE)" }
if ($SkipEmbed) { $env:PYTHONPATH = $oldPath }

# build manifest from dist-info METADATA under the install target (robust for
# --target trees; pip list --path is unreliable for embeddable installs)
$pkgEntries = @()
$metas = Get-ChildItem -LiteralPath $manifestTarget -Directory -Filter "*.dist-info" -ErrorAction SilentlyContinue
foreach ($di in $metas) {
  $metaFile = Join-Path $di.FullName "METADATA"
  if (-not (Test-Path $metaFile)) { continue }
  $name = ""
  $ver = ""
  foreach ($line in (Get-Content -LiteralPath $metaFile -TotalCount 8)) {
    if ($line -like "Name: *")  { $name = $line.Substring(6).Trim() }
    elseif ($line -like "Version: *") { $ver = $line.Substring(9).Trim() }
  }
  if ($name -and $ver) { $pkgEntries += "$name==$ver" }
}
$pkgEntries = $pkgEntries | Sort-Object

$lines = @("# RVC-Vulkan vendored Python deps - generated by tools/vendor_python.ps1 (T3)")
$lines += "# mode: $manifestMode"
$lines += "# python: $(if ($SkipEmbed) { $hostPy } else { $PythonVersion + ' embed ' + $Arch })"
$lines += "# generated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
$lines += "# requested: $($deps -join ' ')"
$lines += "# installed packages:"
$lines += $pkgEntries
Set-Content -LiteralPath (Join-Path $outAbs "vendor_manifest.txt") -Value $lines -Encoding ascii

# ---- size report ------------------------------------------------------------
$sizeMB = [math]::Round(((Get-ChildItem -LiteralPath $outAbs -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB, 2)
Write-Host "=== vendor done ===" -ForegroundColor Cyan
Write-Host "dir   : $outAbs"
Write-Host "mode  : $manifestMode"
Write-Host "deps  : $($deps -join ' ')"
Write-Host "size  : $sizeMB MB"
Write-Host "verify: import numpy/scipy/soundfile/packaging OK$(if ($IncludeAV) { ' + av' })$(if ($IncludeNumba) { ' + numba' })"
Write-Host "manifest: $(Join-Path $outAbs 'vendor_manifest.txt')"
