# Penguin-Bot 一键下载与部署脚本（Windows PowerShell）
# 支持私有仓库（自动复用 gh / Git 登录态或 $env:GITHUB_TOKEN）与公开仓库免 Git 下载部署。

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Repo = if ($env:PENGUIN_BOT_REPO) { $env:PENGUIN_BOT_REPO } else { "Penguin-SAMA/Penguin-Bot" }
$Branch = if ($env:PENGUIN_BOT_BRANCH) { $env:PENGUIN_BOT_BRANCH } else { "main" }
$InstallDir = if ($env:PENGUIN_BOT_DIR) { $env:PENGUIN_BOT_DIR } else { Join-Path (Get-Location) "Penguin-Bot" }
$Token = $env:GITHUB_TOKEN

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Penguin-Bot 一键下载与部署向导" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

function Find-Python311 {
    foreach ($candidate in @("python", "py")) {
        if (-not (Get-Command $candidate -ErrorAction SilentlyContinue)) { continue }
        $prefix = @(if ($candidate -eq "py") { "-3" })
        try {
            $ok = & $candidate @prefix -c "import sys; print(int(sys.version_info >= (3, 11)))" 2>$null
            if ($LASTEXITCODE -eq 0 -and "$ok".Trim() -eq "1") {
                return [PSCustomObject]@{ Exe = $candidate; Arguments = $prefix }
            }
        } catch {}
    }
    return $null
}

function Assert-NativeSuccess([int]$ExitCode, [string]$Operation) {
    if ($ExitCode -ne 0) { throw "$Operation failed (exit code $ExitCode)." }
}

$PyCmd = Find-Python311
if (-not $PyCmd) {
    Write-Host "未检测到 Python 3.11 及以上版本。" -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        $ans = Read-Host "是否使用 winget 自动安装 Python 3.12？(Y/n)"
        if (-not $ans -or $ans -match "^[yY]|^是") {
            winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
            Assert-NativeSuccess $LASTEXITCODE "winget install"
            $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
            $PyCmd = Find-Python311
        }
    }
    if (-not $PyCmd) {
        throw "请先安装 Python 3.11+（https://www.python.org/downloads/，勾选 Add python.exe to PATH）后重新运行。"
    }
}

function Download-RepoZip([string]$AuthToken, [string]$DestDir) {
    $tmpZip = Join-Path ([System.IO.Path]::GetTempPath()) ("penguin_bot_" + [guid]::NewGuid().ToString("N") + ".zip")
    $target = [System.IO.Path]::GetFullPath($DestDir)
    $parent = Split-Path -Parent $target
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    $tmpExtract = Join-Path $parent (".penguin-bot-" + [guid]::NewGuid().ToString("N"))
    try {
        if ($AuthToken) {
            $headers = @{
                "Authorization" = "Bearer $AuthToken"
                "Accept"        = "application/vnd.github+json"
                "User-Agent"    = "Penguin-Bot-Installer"
            }
            $zipUrl = "https://api.github.com/repos/$Repo/zipball/$Branch"
            Invoke-WebRequest -Uri $zipUrl -Headers $headers -OutFile $tmpZip
        } else {
            $zipUrl = "https://github.com/$Repo/archive/refs/heads/$Branch.zip"
            Invoke-WebRequest -Uri $zipUrl -OutFile $tmpZip
        }
        Expand-Archive -Path $tmpZip -DestinationPath $tmpExtract -Force
        $inner = Get-ChildItem -Path $tmpExtract -Directory | Select-Object -First 1
        if (-not $inner -or -not (Test-Path -LiteralPath (Join-Path $inner.FullName "deploy.py") -PathType Leaf)) {
            throw "压缩包不完整，未找到 deploy.py。"
        }
        if (Test-Path -LiteralPath $target) {
            if (-not (Test-Path -LiteralPath $target -PathType Container) -or @(Get-ChildItem -LiteralPath $target -Force).Count) {
                throw "安装目录已存在且不为空，请另选 PENGUIN_BOT_DIR。"
            }
            Remove-Item -LiteralPath $target
        }
        [System.IO.Directory]::Move($inner.FullName, $target)
    } finally {
        if (Test-Path $tmpZip) { Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue }
        if (Test-Path $tmpExtract) { Remove-Item $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

if (Test-Path (Join-Path $InstallDir "deploy.py")) {
    Write-Host "检测到项目目录已存在：$InstallDir" -ForegroundColor Green
    if ((Test-Path (Join-Path $InstallDir ".git")) -and (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-Host "正在拉取最新更新……"
        git -C $InstallDir pull --ff-only
        Assert-NativeSuccess $LASTEXITCODE "git pull"
    }
} else {
    Write-Host "正在下载项目到：$InstallDir" -ForegroundColor Cyan
    if ($Token) {
        Download-RepoZip -AuthToken $Token -DestDir $InstallDir
    } elseif (Get-Command gh -ErrorAction SilentlyContinue) {
        gh repo clone $Repo $InstallDir -- --branch $Branch
        Assert-NativeSuccess $LASTEXITCODE "gh repo clone"
    } elseif (Get-Command git -ErrorAction SilentlyContinue) {
        git clone --branch $Branch "https://github.com/$Repo.git" $InstallDir
        Assert-NativeSuccess $LASTEXITCODE "git clone"
    } else {
        try {
            Download-RepoZip -AuthToken "" -DestDir $InstallDir
        } catch {
            $response = $_.Exception.Response
            if (-not $response -or ([int]$response.StatusCode -notin @(401, 403, 404))) { throw }
            Write-Host "当前仓库为私有仓库且未检测到 Git/gh，请输入只读 GitHub Token 以继续下载：" -ForegroundColor Yellow
            $inputToken = Read-Host "GitHub Personal Access Token"
            if (-not $inputToken) { throw "未提供 Token，无法下载私有仓库。" }
            Download-RepoZip -AuthToken $inputToken.Trim() -DestDir $InstallDir
        }
    }
}

Push-Location $InstallDir
try {
    $exe = $PyCmd.Exe
    $rest = $PyCmd.Arguments
    & $exe @rest deploy.py setup
    Assert-NativeSuccess $LASTEXITCODE "deploy.py setup"

    Write-Host ""
    $runNow = Read-Host "是否现在立即启动协议端与机器人？(Y/n)"
    if (-not $runNow -or $runNow -match "^[yY]|^是") {
        & $exe @rest deploy.py run
        Assert-NativeSuccess $LASTEXITCODE "deploy.py run"
    }
} finally {
    Pop-Location
}
