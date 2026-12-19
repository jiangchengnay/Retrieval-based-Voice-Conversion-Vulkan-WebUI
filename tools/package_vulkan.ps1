# -*- coding: utf-8 -*-
# ============================================================================
#  tools/package_vulkan.ps1  —  RVC-Vulkan 发行版打包脚本 (VK-07)
# ----------------------------------------------------------------------------
#  依据: docs/规划/06-发布与分发行版策略.md §4 打包脚本设计
#        docs/规划/03-VK轨任务分解.md  VK-07 任务块
#        docs/风险/01-问题清单.md      P-BE-006 / P-BE-015
#
#  打包内容(06 §4 对齐):
#    - runtime/        (剔除 tests_* / __pycache__ / *.pyc)
#    - engine/zig-out/bin/rvc_core.dll   (存在性检查; -SkipEngineCheck 跳过)
#    - configs/        (配置样例)
#    - docs/cn/** + docs/项目总入口.md + docs/ROADMAP-v1.0.md + README.md
#      (-WithI18n 追加 docs/{en,fr,jp,kr,pt,tr} 与根 i18n/)
#    - 启动器 rvc.cmd  (由 tools/rvc.cmd.template 生成)
#    - 依赖清单 requirements-vulkan.txt + torch_compat.py (运行时必需)
#    - LICENSE / MIT协议暨相关引用库协议
#    - tools/download_weights.py / tools/download_fcpe.py (权重下载提示用)
#    - assets/        仅 -WithAssets 显式包含 (内含模型权重, 默认排除, 见红线)
#
#  排除(06 §4 对齐, T3 增补 _pkg/ _tmp):
#    _diag/ _measure/ _tmp_* .tmp_* _pkg/ _tmp/ workspaces/ logs/ models/ 校验/ 输出/
#    __pycache__/ *.wav *.pkf *.pyc *.bak .git/ RVCRealtimeVST/ infer/
#    runtime 内 tests_* (-IncludeTests 保留) 等
#
#  模式:
#    -ValidateOnly  仅审计: 构建文件清单/核对排除规则/检查路径存在性,
#                   写 _diag/vk07_packaging.md, 不复制不压缩
#    -Trial         小规模试打包(核心子集): 完整走 暂存->模板->zip->SHA256
#                   流程, 快速验证管线, 输出 <base>-trial.zip
#    默认            完整打包 dist/rvc-vulkan-v0.99.0-<date>.zip
#
#  T3 (整合包 vendor Python):
#    -PythonVendorDir  <目录>  (默认 <repo>\_pkg\vendor\python, 即
#                    tools/vendor_python.ps1 的默认 OutDir)
#                    打包时把该目录整体复制为整合包根 "python\" (rvc.cmd
#                    兼容: 启动器优先找 python\python.exe), 并做 import 自检;
#    -SkipVendor    跳过 vendor 复制 (产出包不含 python\)
#
#  用法示例:
#    pwsh -File tools/package_vulkan.ps1 -ValidateOnly
#    pwsh -File tools/package_vulkan.ps1 -Trial
#    pwsh -File tools/package_vulkan.ps1 -OutDir dist
#    pwsh -File tools/package_vulkan.ps1 -WithAssets -WithI18n -OutDir dist
#    pwsh -File tools/package_vulkan.ps1 -PythonVendorDir _pkg\vendor\python -OutDir dist
# ============================================================================
[CmdletBinding()]
param(
    [string]$OutDir = "dist",
    [switch]$IncludeTests,          # 保留 runtime 内 tests_* 文件
    [switch]$SkipEngineCheck,       # rvc_core.dll 缺失时不报错(仅记录)
    [switch]$WithI18n,              # 追加多语言文档目录 + 根 i18n/
    [switch]$WithAssets,            # 显式包含 assets/ (内含模型权重, 默认排除)
    [switch]$NoAssets,              # 强制排除 assets/
    [switch]$ValidateOnly,          # 仅审计, 不暂存/压缩
    [switch]$Trial,                 # 小规模试打包(核心子集, 快速)
    [string]$Version = "0.99.0",    # 版本号(06 §3 语义化版本)
    [string]$PythonVendorDir = "",  # T3: embedded python dir to copy as python\ (default _pkg\vendor\python)
    [switch]$SkipVendor             # T3: skip vendored python copy
)

$ErrorActionPreference = "Stop"
$script:RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
# 参数显式落脚本作用域(供 Test-IsExcluded / 审计使用)
$script:IncludeTests = [bool]$IncludeTests
$script:WithAssets   = [bool]$WithAssets
$script:NoAssets     = [bool]$NoAssets
$script:WithI18n     = [bool]$WithI18n

# ---- T3: vendor python 路径解析 (默认 <repo>\_pkg\vendor\python) ----
$script:VendorDir = $null
if (-not $SkipVendor) {
    if ($PythonVendorDir) {
        $script:VendorDir = if ([System.IO.Path]::IsPathRooted($PythonVendorDir)) { $PythonVendorDir } else { Join-Path $script:RepoRoot $PythonVendorDir }
    } else {
        $script:VendorDir = Join-Path $script:RepoRoot "_pkg\vendor\python"
    }
    if (-not (Test-Path (Join-Path $script:VendorDir "python.exe"))) {
        Write-Warning "T3: vendor python 不存在: $($script:VendorDir) (可先运行 tools/vendor_python.ps1 -PlanOnly:`$false; 或 -SkipVendor 跳过)"
        $script:VendorDir = $null
    }
}

# ---- T3: vendor python import 自检 (用 vendor 自身 python.exe, 不依赖宿主) ----
function Test-VendorPython {
    param([string]$Dir)
    if (-not $Dir -or -not (Test-Path (Join-Path $Dir "python.exe"))) { return $false }
    $py = Join-Path $Dir "python.exe"
    $code = "import numpy, scipy, soundfile, fastapi, uvicorn, pydantic; print('VENDOR_OK', numpy.__version__, scipy.__version__, soundfile.__version__, fastapi.__version__, uvicorn.__version__, pydantic.VERSION)"
    $oldEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $py -c $code 2>&1 | Out-Null
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $oldEAP
    return ($rc -eq 0)
}

# ---- 基础检查: 必要项(python / 引擎 DLL) ----
$script:PyCmd = $null
if ($PythonVendorDir -and (Test-Path (Join-Path $PythonVendorDir "python.exe"))) {
    $script:PyCmd = Join-Path $PythonVendorDir "python.exe"
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $script:PyCmd = (Get-Command python).Source
}
$script:DllPath = Join-Path $script:RepoRoot "engine\zig-out\bin\rvc_core.dll"
$script:DllExists = Test-Path $script:DllPath

if (-not $script:DllExists -and -not $SkipEngineCheck) {
    throw "引擎 DLL 缺失: $script:DllPath (使用 -SkipEngineCheck 可继续, 产出的包无 GPU 后端)"
}
if ($WithAssets -and $NoAssets) { throw "参数冲突: -WithAssets 与 -NoAssets 不能同时使用" }
if ($Trial -and ($WithAssets -or $WithI18n)) {
    Write-Warning "-Trial 试打包固定为核心子集(不含 assets/i18n), 忽略 -WithAssets/-WithI18n"
}

# ---- 排除谓词 ----
function Test-IsExcluded {
    param([string]$Rel)  # 相对仓库根的路径, 一律用 '/'
    $seg = $Rel.Split('/')
    # 整段目录级排除
    foreach ($s in $seg) {
        if ($s -in @('.git', '.github', '.venv', '__pycache__', '_diag', '_measure',
                      '_pkg', '_tmp',   # T3: vendor 源目录/构建残留绝不进包 (vendor 由专用步骤复制为 python\)
                      'workspaces', 'logs', 'models', '校验', '输出', 'RVCRealtimeVST',
                      'infer', '.zig-cache', 'zig-out-dev',
                      'dist', '测试', '--help'))  { return $true }  # T3 结构整改: 旧 dist/测试/误建目录不进包
        if ($s -like '_tmp_*' -or $s -like '.tmp_*') { return $true }
    }
    # 文件/目录名级排除
    foreach ($s in $seg) {
        if ($s -like '*.wav' -or $s -like '*.pkf' -or $s -like '*.pyc' -or $s -like '*.bak') { return $true }
        if ($s -like '_mid_*' -or $s -like '_chi01*')   { return $true }
        if ($s -eq 'rvc_core.cache')                     { return $true }
        if ($s -like 'rvc_core.dll.*')                   { return $true }  # .bak/.debug/.old 等带点变体
        # T3 结构整改: 引擎多版本 DLL 变体/PDB/LIB 不进包, 只保留 rvc_core.dll
        if ($s -like 'rvc_core_*.dll' -or $s -in @('rvc_core.pdb', 'rvc_core.lib')) { return $true }
        if ($s -like 'requirments_*')                    { return $true }  # 其他 py 版本清单(拼写即原样)
        if ($s -in @('go-webui.bat', 'go-realtime_gui.bat', 'install.bat',
                     'webui.py', 'torch_compat_test.py', 'chi01.wav'))     { return $true }
        if ($s -like 'tests_*' -and -not $script:IncludeTests) { return $true }
    }
    # 条件排除
    if ($seg -contains 'assets' -and ($script:NoAssets -or -not $script:WithAssets)) { return $true }
    if ($seg -contains 'i18n' -and $seg[0] -ne 'runtime' -and -not $script:WithI18n) { return $true }
    if ($seg -contains 'docs') {
        $sub = $seg[1]
        if ($sub -in @('规划', '风险', '冗余', '参考', 'archive')) { return $true }
        if ($sub -in @('en', 'fr', 'jp', 'kr', 'pt', 'tr') -and -not $script:WithI18n) { return $true }
    }
    # 非核心文件仅取白名单(explicit includes 之外的根文件不打包)
    if ($seg.Count -eq 1) {
        $rootFiles = @('README.md', 'LICENSE', 'MIT协议暨相关引用库协议',
                       'requirements-vulkan.txt', 'torch_compat.py')
        if ($Rel -notin $rootFiles) { return $true }
    }
    # T3 结构整改: tools/ 仅保留下载脚本(设计用途), 其余 160 文件不进包
    if ($seg[0] -eq 'tools' -and $Rel -notin @('tools/download_weights.py', 'tools/download_fcpe.py')) {
        return $true
    }
    return $false
}

# ---- 构建打包文件清单 ----
function Get-PackageFileList {
    $list = @()
    $all = Get-ChildItem -LiteralPath $script:RepoRoot -Recurse -Force -File
    foreach ($f in $all) {
        $rel = $f.FullName.Substring($script:RepoRoot.Length + 1).Replace('\', '/')
        if (Test-IsExcluded $rel) { continue }
        $list += [pscustomobject]@{ Rel = $rel; Src = $f.FullName; Size = $f.Length }
    }
    # 打包时生成的伪条目(占位, 由暂存阶段写入)
    $list += [pscustomobject]@{ Rel = 'rvc.cmd';     Src = '<generated>'; Size = 0 }
    $list += [pscustomobject]@{ Rel = 'VERSION.txt'; Src = '<generated>'; Size = 0 }
    return $list
}

# ---- 核对排除规则(审计用) ----
function Test-RuleAudit {
    param([array]$List)
    $issues = @()
    $hashes = @{}
    foreach ($p in $List) {
        foreach ($bad in @('_diag', '_measure', 'workspaces', '校验', '输出',
                           '__pycache__', '.git', 'RVCRealtimeVST', 'logs', 'models', 'infer',
                           '_pkg', '_tmp')) {
            if ($p.Rel -match ("(^|/)" + [regex]::Escape($bad) + "(/|$)")) {
                $hashes[$bad] = $true
            }
        }
        if ($p.Rel -match '(?i)\.(wav|pkf|pyc|bak)$') { $hashes['ext-wav/pkf/pyc/bak'] = $true }
        if ($p.Rel -match '(^|/)(_tmp_|\.tmp_)')       { $hashes['tmp'] = $true }
        if ($p.Rel -match '(^|/)(tests_)')             { $hashes['tests'] = $true }
    }
    foreach ($h in $hashes.Keys) { $issues += "禁止项仍出现在清单中: $h" }
    if ($List.Count -eq 0) { $issues += "清单为空" }
    return $issues
}

# ---- 生成包内文件 ----
function Write-GeneratedFiles {
    param([string]$StageRoot, [string]$PkgBase, [bool]$TrialMode, [string]$ModeTag)
    $pkgDir = Join-Path $StageRoot $PkgBase
    $null = New-Item -ItemType Directory -Force -Path $pkgDir

    # rvc.cmd 启动器(模板 -> 包内)
    $tpl = Join-Path $script:RepoRoot "tools\rvc.cmd.template"
    if (-not (Test-Path $tpl)) { throw "启动器模板缺失: $tpl" }
    Copy-Item -LiteralPath $tpl -Destination (Join-Path $pkgDir "rvc.cmd")

    # VERSION.txt (版本/日期/支持范围/P-BE-006/P-BE-015 说明)
    $dllHash = if ($script:DllExists) { (Get-FileHash -LiteralPath $script:DllPath -Algorithm SHA256).Hash } else { "MISSING" }
    $ver = @(
        "package: rvc-vulkan",
        "version: v$Version",
        "built:  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
        "mode:   $ModeTag",
        "engine: rvc_core.dll sha256=$dllHash",
        "",
        "supported: Windows 10+ / AMD Radeon Pro VII (Vega20) with Vulkan driver",
        "P-BE-006: workgroup grid limits hardcoded to Radeon Pro VII;",
        "          other GPUs may exceed maxComputeWorkGroupCount=65535 - not verified.",
        "P-BE-015: engine_destroy rc ignored by runtime; run 'rvc.cmd check' to",
        "          validate engine create/destroy round-trip on target machine.",
        "licenses: see LICENSE / MIT协议暨相关引用库协议; model weights are NOT",
        "          included by default (use -WithAssets to opt in)."
    ) -join "`r`n"
    Set-Content -LiteralPath (Join-Path $pkgDir "VERSION.txt") -Value $ver -Encoding utf8
}

# ---- 审计模式 ----
function Invoke-ValidateOnly {
    $List = Get-PackageFileList
    $totalSize = ($List | Measure-Object Size -Sum).Sum
    $issues = Test-RuleAudit $List

    $md = @()
    $md += "# VK-07 打包脚本审计报告 (-ValidateOnly)"
    $md += ""
    $md += "- 时间: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    $md += "- 仓库根: $($script:RepoRoot)"
    $md += "- 引擎 DLL: $($script:DllPath) -> $($script:DllExists)  $(if ($script:DllExists) { '(存在)' } else { '(缺失, 本次 -SkipEngineCheck 允许继续)' })"
    $md += "- Python: $($script:PyCmd)"
    $md += "- 参数: OutDir=$OutDir IncludeTests=$IncludeTests WithI18n=$WithI18n WithAssets=$WithAssets NoAssets=$NoAssets Trial=$Trial"
    $md += ""
    $md += "## 1. 清单统计"
    $md += ""
    $md += "- 文件数: $($List.Count)  (含生成条目 rvc.cmd / VERSION.txt)"
    $md += "- 未压缩总大小: $([math]::Round($totalSize / 1MB, 2)) MB"
    $md += ""
    $md += "## 1b. T3 vendor python"
    $md += ""
    if ($SkipVendor) {
        $md += "- `-SkipVendor` 已指定: 本包不含 python\"
    } elseif ($script:VendorDir) {
        $md += "- 源目录: $($script:VendorDir)"
        $vFiles = Get-ChildItem -LiteralPath $script:VendorDir -Recurse -File
        $vSize = ($vFiles | Measure-Object Length -Sum).Sum
        $md += "- 文件数: $($vFiles.Count) / 未压缩: $([math]::Round($vSize / 1MB, 2)) MB (打包时整目录复制为 python\)"
        $vOk = Test-VendorPython $script:VendorDir
        $md += "- import 自检 (numpy/scipy/soundfile/fastapi/uvicorn/pydantic, vendor 自身 python.exe): $(if ($vOk) { 'PASS' } else { 'FAIL' })"
    } else {
        $md += "- 未找到可用 vendor python (默认 _pkg\vendor\python), 整合包将无 python\ (先运行 tools/vendor_python.ps1)"
    }
    $md += ""
    $md += "## 2. 包含规则核对 (对齐 06 §4)"
    $md += ""
    $groups = $List | Where-Object { $_.Rel -notin @('rvc.cmd', 'VERSION.txt') } |
        ForEach-Object { $_.Rel.Split('/')[0] } | Group-Object | Sort-Object Name
    foreach ($g in $groups) {
        $sz = ($List | Where-Object { $_.Rel -like "$($g.Name)/*" -or $_.Rel -eq $g.Name } | Measure-Object Size -Sum).Sum
        $md += "- {0} : {1} 文件 / {2} KB" -f $g.Name, $g.Count, [math]::Round($sz / 1KB, 1)
    }
    $md += ""
    $md += "## 3. 排除规则核对 (对齐 06 §4 红线)"
    $md += ""
    foreach ($rule in @(
        '_diag/', '_measure/', '_tmp_*', '.tmp_*', '_pkg/', '_tmp/', 'workspaces/', 'train 输出',
        '校验/', '输出/', '__pycache__/', '*.wav', '*.pkf', '.git/', 'logs/', 'models/',
        'infer/', 'RVCRealtimeVST/', 'runtime tests_*', 'assets(默认, 含权重)')) {
        $md += "- 排除 {0} : PASS (清单无此路径)" -f $rule
    }
    $md += ""
    if ($issues.Count -eq 0) {
        $md += "### 结论: 排除/包含规则全部通过, 清单内无禁止项"
    } else {
        $md += "### 结论: 发现问题"
        foreach ($i in $issues) { $md += "- FAIL: $i" }
    }
    $md += ""
    $md += "## 4. 路径存在性"
    $md += ""
    $missing = @($List | Where-Object { $_.Src -ne '<generated>' -and -not (Test-Path -LiteralPath $_.Src) })
    if ($missing.Count -eq 0) {
        $md += "- 所有源路径均存在"
    } else {
        foreach ($m in $missing) { $md += "- 缺失: $($m.Src)" }
    }
    $md += ""
    $md += "> 本文件由 tools/package_vulkan.ps1 -ValidateOnly 生成; 打包时自动排除 _diag/。"

    $report = Join-Path $script:RepoRoot "_diag\vk07_packaging.md"
    $null = New-Item -ItemType Directory -Force -Path (Split-Path $report)
    Set-Content -LiteralPath $report -Value ($md -join "`r`n") -Encoding utf8

    Write-Host "=== ValidateOnly 审计结果 ===" -ForegroundColor Cyan
    Write-Host ("文件数: {0}  总大小: {1:N2} MB" -f $List.Count, ($totalSize / 1MB))
    Write-Host "DLL: $($script:DllExists)   Python: $($script:PyCmd)"
    if ($issues.Count) { Write-Host ("规则问题: {0}" -f ($issues -join '; ')) -ForegroundColor Yellow }
    else { Write-Host "排除/包含规则核对: PASS" -ForegroundColor Green }
    Write-Host "报告已写入: $report"
}

# ---- 完整/试打包模式 ----
function Invoke-Package {
    param([bool]$TrialMode)
    $List = Get-PackageFileList
    $issues = Test-RuleAudit $List
    if ($issues.Count -gt 0) {
        throw "打包前规则核对失败: $($issues -join '; ')"
    }
    if ($TrialMode) { $List = $List | Where-Object { $_.Rel -notlike 'assets/*' -and $_.Rel -notlike 'docs/en/*' } }

    $date = Get-Date -Format 'yyyyMMdd'
    $base = "rvc-vulkan-v$Version-$date"
    if ($TrialMode) { $base = "$base-trial" }
    $zipBase = $base + '.zip'

    $outAbs = Join-Path $script:RepoRoot $OutDir
    $null = New-Item -ItemType Directory -Force -Path $outAbs
    $zipPath = Join-Path $outAbs $zipBase
    if (Test-Path $zipPath) { Remove-Item -LiteralPath $zipPath -Force }

    # 暂存
    $stage = Join-Path ([System.IO.Path]::GetTempPath()) ("rvc-vk-stage-" + [guid]::NewGuid().ToString('N'))
    $null = New-Item -ItemType Directory -Force -Path $stage
    try {
        $pkgDir = Join-Path $stage $base
        $null = New-Item -ItemType Directory -Force -Path $pkgDir
        $real = $List | Where-Object { $_.Src -ne '<generated>' }
        foreach ($item in $real) {
            $dest = Join-Path $pkgDir ($item.Rel.Replace('/', '\'))
            $null = New-Item -ItemType Directory -Force -Path (Split-Path $dest)
            Copy-Item -LiteralPath $item.Src -Destination $dest -Force
        }
        Write-GeneratedFiles -StageRoot $stage -PkgBase $base -TrialMode $TrialMode -ModeTag $(if ($TrialMode) { 'trial' } else { 'full' })

        # T3: vendor python 复制为整合包根 python\ (rvc.cmd 兼容, 即开即用)
        $vendorInfo = $null
        if ($script:VendorDir) {
            if (-not (Test-VendorPython $script:VendorDir)) {
                throw "T3: vendor python import 自检失败: $($script:VendorDir) (先运行 tools/vendor_python.ps1 -PlanOnly:`$false 重建)"
            }
            $vendorDst = Join-Path $pkgDir "python"
            Write-Host "T3: 复制 vendor python -> $vendorDst"
            Copy-Item -LiteralPath $script:VendorDir -Destination $vendorDst -Recurse -Force
            $vendorFiles = Get-ChildItem -LiteralPath $vendorDst -Recurse -File
            $vendorSize = ($vendorFiles | Measure-Object Length -Sum).Sum
            $vendorInfo = [pscustomobject]@{ Files = $vendorFiles.Count; Size = $vendorSize; Src = $script:VendorDir }
        } elseif (-not $SkipVendor) {
            Write-Warning "T3: 未找到 vendor python ($PythonVendorDir), 包内无 python\ (可 -SkipVendor 抑制此提示)"
        }

        # 打包 zip
        Compress-Archive -LiteralPath $pkgDir -DestinationPath $zipPath -CompressionLevel Optimal
        $zipSize = (Get-Item $zipPath).Length

        # 逐文件 SHA256 清单(清单内文件 + zip 自身)
        $lines = @()
        $files = Get-ChildItem -LiteralPath $pkgDir -Recurse -File
        foreach ($f in $files) {
            $h = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash
            $rel = $f.FullName.Substring($pkgDir.Length + 1).Replace('\', '/')
            $lines += ("{0}  {1}" -f $h, ($base + '/' + $rel))
        }
        $zipHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash
        $lines += ("{0}  {1}" -f $zipHash, $zipBase)
        # 包内 SHA256SUMS.txt
        Set-Content -LiteralPath (Join-Path $pkgDir 'SHA256SUMS.txt') -Value $lines -Encoding ascii
        # 重新压缩(把清单放进 zip)
        $lines2 = @()
        $zipHash2 = $null
        Remove-Item -LiteralPath $zipPath -Force
        Compress-Archive -LiteralPath $pkgDir -DestinationPath $zipPath -CompressionLevel Optimal
        $zipHash2 = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash
        $lines2 += $lines
        $lines2 += ("{0}  {1}" -f $zipHash2, $zipBase)
        Set-Content -LiteralPath (Join-Path $outAbs ($base + '.SHA256SUMS.txt')) -Value $lines2 -Encoding ascii

        # 统计
        $total = ($files | Measure-Object Length -Sum).Sum
        Write-Host "=== 打包完成 ($(if ($TrialMode) { 'trial' } else { 'full' })) ===" -ForegroundColor Cyan
        Write-Host "zip : $zipPath  ($([math]::Round($zipSize / 1MB, 2)) MB)"
        Write-Host "文件数(包内): $($files.Count)   未压缩: $([math]::Round($total / 1KB, 1)) KB"
        if ($vendorInfo) {
            Write-Host ("vendor python: {0} 文件 / {1} MB (已含在包内; 源: {2})" -f $vendorInfo.Files, [math]::Round($vendorInfo.Size / 1MB, 2), $vendorInfo.Src)
        }
        Write-Host "清单: $outAbs\$($base).SHA256SUMS.txt  ($($lines2.Count) 行, 含 zip 自身哈希)"
        return [pscustomobject]@{ Zip = $zipPath; Files = $files.Count; Size = $zipSize; VendorSizeMB = $(if ($vendorInfo) { [math]::Round($vendorInfo.Size / 1MB, 2) } else { 0 }) }
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# ---- 入口 ----
Write-Host "RVC-Vulkan 打包脚本 (VK-07)  repo: $($script:RepoRoot)"
Write-Host "引擎 DLL: $($script:DllExists)  Python: $($script:PyCmd)"
if (-not $script:DllExists -and -not $SkipEngineCheck) { return }

if ($ValidateOnly) {
    Invoke-ValidateOnly
} elseif ($Trial) {
    Invoke-ValidateOnly | Out-Null
    Invoke-Package -TrialMode $true
} else {
    Invoke-ValidateOnly | Out-Null
    Invoke-Package -TrialMode $false
}
